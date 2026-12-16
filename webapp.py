"""Step 8: the live application. One FastAPI process holds everything:

  /                 leads, the 7 demo customers, lead ingestion (CSV upload or a form)
  /leads/{id}       chat as the customer; see what the agent did and why (tools, cost, plans)
  /inbox            humans: escalated customers, reply, record the token payment, hand back to AI
  /outbox           what the follow-up engine sent, per channel (delivery is simulated)
  /dashboard        the live management report (step 6), from the same database
  /evaluation       evaluation results and model selection (step 7)
  /admin            demo controls: AI failure switch, demo clock, run the engine or the report now,
                    edit business rules and the product catalog live, reset the demo data
  /api/...          JSON endpoints, e.g. POST /api/leads/{id}/messages for a WhatsApp webhook
  /healthz          for the hosting platform

The follow-up engine runs every 5 minutes and the daily report at 08:30 IST, inside this
process (scheduler.py). Run:  uvicorn webapp:app --port 8000

Configuration (environment): ANTHROPIC_API_KEY (without it, a rule-based stand-in answers and a
banner says so), DATABASE_URL, DATA_DIR, APP_PASSWORD (HTTP basic auth on everything but
/healthz), DAILY_BUDGET_USD, ENABLE_SCHEDULER, SMTP_* / REPORT_WEBHOOK_URL for report delivery.
"""
from __future__ import annotations

import csv
import io
import json
import os
import secrets
from datetime import timedelta
from pathlib import Path
from typing import Optional

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse, RedirectResponse
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel

import runtime
from agent import SalesAgent
from classifier import IntentClassifier
from config import settings
from db import init_db, make_engine
from followups import FollowUpEngine
from ingest import ingest_rows
from knowledge import KnowledgeBase
from models import (TERMINAL_STAGES, Channel, Disposition, LeadStage, LossReason, Message, utcnow)
from policy import to_ist
from reports import collect, render_html, run_daily_report
from repository import Repository
from synthetic_activity import SYNTHETIC_SOURCE, build_activity
from synthetic_leads import DEMO_SCENARIOS, build_demo_scenarios, generate_rows

from logger import get_logger

log = get_logger("app")

HERE = Path(__file__).parent
templates = Jinja2Templates(directory=str(HERE / "templates" / "app"))
templates.env.filters["ist"] = lambda d: to_ist(d).strftime("%a %d %b %H:%M") if d else "–"


# ===================================================================== state
class AppState:
    """Everything the app holds, built once. Tests build their own with a scripted model."""

    def __init__(self, db_url: str, llm=None, enable_scheduler: bool = False):
        self.clock = runtime.Clock()
        self.engine_db = make_engine(db_url)
        init_db(self.engine_db)
        self.repo = Repository(self.engine_db)
        self.mode = "custom"
        if llm is None:
            llm, self.mode = self._default_llm()
        self.llm = runtime.ResilientLLM(llm, self.repo, self.clock)
        self.kb = KnowledgeBase()
        uses_model = self.mode == "anthropic"
        self.agent = SalesAgent(self.repo, self.kb, self.llm, now_fn=self.clock.now,
                                classifier=IntentClassifier(self.llm if uses_model else None, settings.classifier_model),
                                summarizer=self.llm if uses_model else None)
        self.engine = FollowUpEngine(self.repo, self.agent, now_fn=self.clock.now,
                                     skip_sources=frozenset({SYNTHETIC_SOURCE}))
        self.last_tick = None
        self.last_report = None
        log.info("app state ready: mode=%s db=%s", self.mode, self.engine_db.url.render_as_string(hide_password=True))
        self.scheduler = None
        if enable_scheduler:
            from scheduler import make_scheduler
            self.scheduler = make_scheduler(self.engine, every_minutes=int(os.getenv("TICK_MINUTES", "5")),
                                            on_tick=self._on_tick, daily_report=self.daily_report)

    @staticmethod
    def _default_llm():
        if os.getenv("ANTHROPIC_API_KEY"):
            from llm import AnthropicClient
            return AnthropicClient(), "anthropic"
        from evaluation import RuleBotLLM                   # no key: an honest, labelled stand-in
        return RuleBotLLM(), "rulebot"

    def _on_tick(self, report):
        self.last_tick = {"at": self.clock.now(), "summary": report.summary(), "lines": report.lines[-30:]}

    def tick(self):
        r = self.engine.tick()
        self._on_tick(r)
        return r

    def daily_report(self):
        note = "Includes synthetic history (source=synthetic_history) behind the live demo leads."
        r, d = run_daily_report(self.repo, llm=self.llm if self.mode == "anthropic" else None,
                                out_dir=runtime.DATA_DIR / "reports", now=self.clock.now(), data_note=note)
        self.last_report = {"at": self.clock.now(), "files": d.files, "email": d.email, "webhook": d.webhook}
        return r, d

    def reload_kb(self):
        self.kb = KnowledgeBase()
        self.agent.kb = self.kb

    def reset_demo(self, history: bool = True, random_leads: int = 12):
        log.warning("demo data reset (history=%s, random leads=%d)", history, random_leads)
        init_db(self.engine_db, reset=True)
        self.clock.reset()
        if history:
            build_activity(self.repo, end=self.clock.now())
        ingest_rows(self.repo, generate_rows(random_leads, seed=5))
        build_demo_scenarios(self.repo, now=self.clock.now())


STATE: Optional[AppState] = None


def get_state() -> AppState:
    global STATE
    if STATE is None:
        STATE = AppState(os.getenv("DATABASE_URL", settings.database_url),
                         enable_scheduler=os.getenv("ENABLE_SCHEDULER", "1") == "1")
        if not STATE.repo.list_leads(limit=1):             # first start: give the demo something to show
            STATE.reset_demo()
        if STATE.scheduler:
            STATE.scheduler.start()
    return STATE


# ====================================================================== auth
_basic = HTTPBasic(auto_error=False)


def guard(creds: Optional[HTTPBasicCredentials] = Depends(_basic)):
    """HTTP basic auth when APP_PASSWORD is set (any user name). A public demo must not be an open
    door to the AI budget or the admin switches."""
    pw = os.getenv("APP_PASSWORD")
    if not pw:
        return
    if creds is None or not secrets.compare_digest(creds.password.encode(), pw.encode()):
        raise HTTPException(401, "authentication required", headers={"WWW-Authenticate": "Basic"})


app = FastAPI(title="SunPeak Solar AI sales agent", dependencies=[Depends(guard)])


# ==================================================================== helpers
def _ctx(request: Request, **kw) -> dict:
    st = get_state()
    waiting = sum(1 for l in st.repo.list_leads(stage=LeadStage.ESCALATED) if l.source != SYNTHETIC_SOURCE)
    return {"request": request, "st": st, "now": st.clock.now(), "mode": st.mode, "fault": st.llm.fault,
            "offset_h": round(st.clock.offset.total_seconds() / 3600, 1), "waiting": waiting, **kw}


def _lead_or_404(lead_id: str):
    lead = get_state().repo.get_lead(lead_id)
    if lead is None:
        raise HTTPException(404, f"no lead {lead_id}")
    return lead


def _back(url: str, msg: str = "") -> RedirectResponse:
    from urllib.parse import quote
    sep = "&" if "?" in url else "?"
    return RedirectResponse(f"{url}{sep}msg={quote(msg[:300])}" if msg else url, status_code=303)


# ====================================================================== pages
@app.get("/", response_class=HTMLResponse)
def home(request: Request, msg: str = "", show: str = "live"):
    st = get_state()
    leads = st.repo.list_leads()
    if show == "live":
        leads = [l for l in leads if l.source != SYNTHETIC_SOURCE]
    demo_ids = {k: f"L-demo-{k}" for k in DEMO_SCENARIOS}
    pending = {}
    for f in st.repo.all_pending_followups():
        pending.setdefault(f.lead_id, f)
    return templates.TemplateResponse(request, "home.html", _ctx(
        request, leads=leads[:200], scenarios=DEMO_SCENARIOS, demo_ids=demo_ids, pending=pending, msg=msg, show=show,
        counts=st.repo.counts_by_stage()))


@app.get("/leads/{lead_id}", response_class=HTMLResponse)
def lead_page(request: Request, lead_id: str, msg: str = ""):
    st = get_state()
    lead = _lead_or_404(lead_id)
    key = next((k for k in DEMO_SCENARIOS if f"L-demo-{k}" == lead_id), None)
    return templates.TemplateResponse(request, "lead.html", _ctx(
        request, lead=lead, messages=st.repo.get_messages(lead_id), scenario=DEMO_SCENARIOS.get(key) if key else None,
        pending=st.repo.pending_followups(lead_id), decisions=st.repo.get_decisions(lead_id)[-12:],
        dispositions=st.repo.get_dispositions(lead_id)[-6:], bookings=st.repo.get_bookings(lead_id),
        plan=st.engine.decide_for(lead), channels=[c.value for c in Channel], msg=msg))


@app.post("/leads/{lead_id}/message")
def lead_message(lead_id: str, text: str = Form(...), channel: str = Form("whatsapp")):
    _lead_or_404(lead_id)
    text = text.strip()[:2000]
    if text:
        get_state().agent.handle_message(lead_id, text, Channel(channel))
    return _back(f"/leads/{lead_id}#bottom")


@app.post("/leads/{lead_id}/human")
def human_action(lead_id: str, action: str = Form(...), text: str = Form(""), reason: str = Form("other")):
    st = get_state()
    lead = _lead_or_404(lead_id)
    now = st.clock.now()
    log.info("human action %r on lead %s", action, lead_id)
    if action == "reply" and text.strip():
        st.repo.add_message(Message(id=f"M-h-{secrets.token_hex(5)}", lead_id=lead_id, role="human",
                                    channel=lead.consent.preferred_channel or Channel.WHATSAPP,
                                    text=text.strip()[:2000], created_at=now))
    elif action == "converted":
        st.repo.record_conversion(lead_id, settings.rules.token_amount_inr, when=now)
        st.repo.add_disposition(Disposition(lead_id=lead_id, summary=f"{lead.name}: token paid.", outcome="converted",
                                            next_action="installation", created_at=now))
    elif action == "lost":
        st.repo.mark_lost(lead_id, LossReason(reason))
        st.repo.add_disposition(Disposition(lead_id=lead_id, summary=f"{lead.name}: marked lost by sales ({reason}).",
                                            outcome="lost", created_at=now))
    elif action == "handback":
        # Back to the stage it had before the handover; the AI picks up from the full history.
        prev = next((s.stage for s in reversed(lead.stage_history)
                     if s.stage not in (LeadStage.ESCALATED, *TERMINAL_STAGES)), LeadStage.CONTACTED)
        lead.stage = prev
        st.repo.upsert_lead(lead)
        st.repo.add_message(Message(id=f"M-s-{secrets.token_hex(5)}", lead_id=lead_id, role="system",
                                    channel=Channel.WEB_CHAT, text=f"HANDED BACK to AI at stage {prev.value}",
                                    created_at=now))
    else:
        raise HTTPException(400, "unknown action")
    return _back(f"/leads/{lead_id}", f"done: {action}")


@app.get("/inbox", response_class=HTMLResponse)
def inbox(request: Request):
    st = get_state()
    rep = collect(st.repo, now=st.clock.now())
    live = [w for w in rep.waiting_for_human if not w["lead_id"].startswith("L-syn")]
    others = [l for l in st.repo.list_leads(stage=LeadStage.ESCALATED)
              if l.source != SYNTHETIC_SOURCE and l.id not in {w["lead_id"] for w in live}]
    return templates.TemplateResponse(request, "inbox.html", _ctx(request, waiting=live, picked_up=others,
                                                                   synthetic_waiting=len(rep.waiting_for_human) - len(live)))


@app.get("/outbox", response_class=HTMLResponse)
def outbox(request: Request):
    st = get_state()
    msgs = [m for m in st.repo.messages_between(st.clock.now() - timedelta(days=14), None)
            if m.role == "agent" and m.outbound and not m.lead_id.startswith("L-syn")]
    names = {l.id: l.name for l in st.repo.list_leads()}
    return templates.TemplateResponse(request, "outbox.html", _ctx(request, msgs=list(reversed(msgs))[:200], names=names,
                                                                    decisions=[d for d in st.repo.get_decisions()
                                                                               if not d.lead_id.startswith("L-syn")][-40:][::-1]))


@app.get("/dashboard", response_class=HTMLResponse)
def dashboard():
    st = get_state()
    r = collect(st.repo, now=st.clock.now(),
                data_note="Live database: the demo customers plus synthetic history (14 days) so the trends have data.")
    return HTMLResponse(render_html(r).replace('<div class="viz-root"><div class="wrap">',
                                               '<div class="viz-root"><div class="wrap"><p><a href="/">← back to the app</a></p>', 1))


@app.get("/evaluation", response_class=HTMLResponse)
def evaluation_page(request: Request):
    import markdown
    docs = []
    for name in ("evaluation/EVALUATION.md", "MODEL_SELECTION.md"):
        p = HERE / "docs" / name
        if p.exists():
            docs.append(markdown.markdown(p.read_text(encoding="utf-8"), extensions=["tables", "fenced_code"]))
    return templates.TemplateResponse(request, "doc.html", _ctx(request, title="Evaluation", bodies=docs))


@app.get("/docs/{name}", response_class=HTMLResponse)
def doc_page(request: Request, name: str):
    import markdown
    allowed = {"architecture": "ARCHITECTURE.md", "economics": "UNIT_ECONOMICS.md", "limitations": "LIMITATIONS.md",
               "demo": "DEMO_SCRIPT.md", "solution": "SOLUTION.md"}
    if name not in allowed or not (HERE / "docs" / allowed[name]).exists():
        raise HTTPException(404)
    body = markdown.markdown((HERE / "docs" / allowed[name]).read_text(encoding="utf-8"), extensions=["tables", "fenced_code"])
    return templates.TemplateResponse(request, "doc.html", _ctx(request, title=allowed[name], bodies=[body]))


# ===================================================================== ingestion
@app.post("/ingest")
async def ingest(file: Optional[UploadFile] = File(None), name: str = Form(""), phone: str = Form(""),
                 email: str = Form(""), city: str = Form(""), monthly_bill_inr: str = Form(""),
                 consent_channels: str = Form("")):
    st = get_state()
    if file is not None and file.filename:
        raw = (await file.read())[:2_000_000].decode("utf-8-sig", errors="replace")
        rows = list(csv.DictReader(io.StringIO(raw)))
    else:
        rows = [{"name": name, "phone": phone, "email": email, "city": city, "monthly_bill_inr": monthly_bill_inr,
                 "consent_channels": consent_channels, "source": "web_form"}]
    log.info("ingest request: %d row(s) via %s", len(rows), "CSV upload" if file is not None and file.filename else "form")
    rep = ingest_rows(st.repo, rows)
    st.engine.plan()                                        # new leads get their first contact planned right away
    return _back("/", rep.summary() + "".join(f"; row {n}: {why}" for n, why in rep.rejected[:5]))


@app.get("/sample_leads.csv", response_class=PlainTextResponse)
def sample_csv():
    rows = generate_rows(6, seed=99)
    out = io.StringIO()
    w = csv.DictWriter(out, fieldnames=["name", "phone", "email", "city", "source", "monthly_bill_inr", "consent_channels"])
    w.writeheader()
    for r in rows:
        w.writerow({k: r.get(k, "") for k in w.fieldnames})
    return PlainTextResponse(out.getvalue(), media_type="text/csv",
                             headers={"Content-Disposition": "attachment; filename=sample_leads.csv"})


# ========================================================================= admin
@app.get("/admin", response_class=HTMLResponse)
def admin(request: Request, msg: str = ""):
    st = get_state()
    cat_path, kn_path = runtime.catalog_paths()
    return templates.TemplateResponse(request, "admin.html", _ctx(
        request, msg=msg, llm_status=st.llm.status(), rules=settings.rules, catalog=st.kb.catalog,
        knowledge=json.loads(kn_path.read_text(encoding="utf-8")), edited=cat_path.parent == runtime.DATA_DIR,
        last_tick=st.last_tick, last_report=st.last_report,
        jobs=[(j.id, j.next_run_time) for j in st.scheduler.get_jobs()] if st.scheduler else []))


@app.post("/admin/fault")
def admin_fault(mode: str = Form(...)):
    try:
        get_state().llm.set_fault(mode)
    except ValueError as e:
        raise HTTPException(400, str(e))
    return _back("/admin", f"AI fault mode: {mode}")


@app.post("/admin/clock")
def admin_clock(hours: float = Form(0), reset: str = Form("")):
    st = get_state()
    if reset:
        st.clock.reset()
    elif 0 < hours <= 24 * 30:
        st.clock.advance(hours)
    r = st.tick()                                           # time moved: let the engine act on it now
    return _back("/admin", f"clock now {to_ist(st.clock.now()):%a %d %b %H:%M} IST; engine: {r.summary()}")


@app.post("/admin/tick")
def admin_tick():
    return _back("/admin", "engine: " + get_state().tick().summary())


@app.post("/admin/report")
def admin_report():
    get_state().daily_report()
    return _back("/dashboard")


@app.post("/admin/rules")
def admin_rules(max_agent_discount_pct: float = Form(...), contact_window_start_hour: int = Form(...),
                contact_window_end_hour: int = Form(...), max_unanswered_followups: int = Form(...)):
    st = get_state()
    try:
        runtime.update_rules(max_agent_discount_pct=max_agent_discount_pct,
                             contact_window_start_hour=contact_window_start_hour,
                             contact_window_end_hour=contact_window_end_hour,
                             max_unanswered_followups=max_unanswered_followups)
        cat = dict(st.kb.catalog)                           # keep the knowledge base's policy text in step
        cat["policies"] = {**cat.get("policies", {}), "max_agent_discount_pct": max_agent_discount_pct}
        runtime.save_catalog(cat)
        st.reload_kb()
    except ValueError as e:
        return _back("/admin", f"rejected: {e}")
    return _back("/admin", "business rules updated; the next reply uses them")


@app.post("/admin/catalog")
async def admin_catalog(request: Request):
    st = get_state()
    form = await request.form()
    cat = json.loads(json.dumps(st.kb.catalog))
    try:
        if form.get("raw_products"):
            cat = json.loads(form["raw_products"])
        else:
            for p in cat["products"]:
                if f"price_{p['id']}" in form:
                    p["price_inr"] = int(str(form[f"price_{p['id']}"]).replace(",", "").strip())
                if f"name_{p['id']}" in form:
                    p["name"] = str(form[f"name_{p['id']}"]).strip() or p["name"]
        runtime.save_catalog(cat)
        if form.get("raw_knowledge"):
            runtime.save_knowledge(json.loads(form["raw_knowledge"]))
        st.reload_kb()
    except (ValueError, KeyError, json.JSONDecodeError) as e:
        return _back("/admin", f"rejected, nothing changed: {e}")
    return _back("/admin", "catalog saved and reloaded; the next reply uses the new facts")


@app.post("/admin/catalog/reset")
def admin_catalog_reset():
    runtime.reset_catalog()
    get_state().reload_kb()
    return _back("/admin", "catalog back to the defaults")


@app.post("/admin/reset")
def admin_reset(confirm: str = Form(""), history: str = Form("")):
    if confirm.strip().upper() != "RESET":
        return _back("/admin", "type RESET to confirm")
    get_state().reset_demo(history=bool(history))
    return _back("/", "demo data reset")


# =========================================================================== api
class InboundMessage(BaseModel):
    text: str
    channel: Channel = Channel.WHATSAPP


@app.post("/api/leads/{lead_id}/messages")
def api_message(lead_id: str, body: InboundMessage):
    """Integration point for a real channel (e.g. a WhatsApp Business webhook): customer text in, reply out."""
    _lead_or_404(lead_id)
    r = get_state().agent.handle_message(lead_id, body.text[:2000], body.channel)
    return {"reply": r.text, "suppressed": r.suppressed, "intent": r.intent.value if r.intent else None,
            "tools": [t["name"] for t in r.tools_used], "escalated": r.escalated, "degraded": r.degraded,
            "latency_ms": r.latency_ms, "cost_usd": r.cost_usd}


@app.post("/api/leads")
def api_leads(rows: list[dict]):
    rep = ingest_rows(get_state().repo, rows[:1000])
    get_state().engine.plan()
    return {"created": rep.created, "ids": rep.created_ids, "duplicates": rep.duplicates,
            "blocked_opted_out": rep.blocked_opted_out, "rejected": rep.rejected}


@app.get("/api/leads/{lead_id}")
def api_lead(lead_id: str):
    st = get_state()
    lead = _lead_or_404(lead_id)
    return {"lead": json.loads(lead.model_dump_json()),
            "messages": [json.loads(m.model_dump_json()) for m in st.repo.get_messages(lead_id)]}


@app.get("/api/report")
def api_report():
    st = get_state()
    return JSONResponse(json.loads(collect(st.repo, now=st.clock.now()).to_json()))


def healthz() -> dict:
    st = get_state()
    try:
        st.repo.list_leads(limit=1)
        db = "ok"
    except Exception as e:                                  # noqa: BLE001
        db = f"error: {e}"
    return {"status": "ok" if db == "ok" else "degraded", "db": db, "mode": st.mode, "llm": st.llm.status(),
            "scheduler": bool(st.scheduler and st.scheduler.running),
            "last_tick": str(st.last_tick["at"]) if st.last_tick else None}


@app.middleware("http")
async def health_without_auth(request: Request, call_next):
    """/healthz answers before routing, so the hosting platform can probe it without the password.
    Every other request is logged with its status and duration."""
    if request.url.path == "/healthz":
        return JSONResponse(healthz())
    import time
    t0 = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        log.exception("request failed: %s %s", request.method, request.url.path)
        raise
    ms = (time.perf_counter() - t0) * 1000
    (log.warning if response.status_code >= 400 else log.info)(
        "%s %s -> %d (%.0f ms)", request.method, request.url.path, response.status_code, ms)
    return response
