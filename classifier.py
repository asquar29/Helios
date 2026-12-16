"""Intent and sentiment classification, plus the hard opt-out check.

Two layers, on purpose:

* A cheap model reads each message and labels the intent and mood. Reports use
  this, and it decides whether an angry customer should reach a human.
* Plain rules do the same job as a fallback. If the model is down or returns
  junk, classification still works, just a little less cleverly.

Opt-out detection is rules-first and never depends on a model. Honouring "stop"
is a legal and trust matter, so it must work even when the AI is having a bad day.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Optional

from llm import LLMClient, LLMError
from models import Intent

from logger import get_logger

log = get_logger("classifier")

# ----------------------------------------------------------------- opt-out
_OPT_OUT_PATTERNS = [
    r"\bstop\s+(?:\w+\s+){0,2}(?:messag\w*|text\w*|call\w*|contact\w*|send\w*|email\w*|bother\w*|disturb\w*|whatsapp)",
    r"^\W*(?:please\s+)?stop\W*$",
    r"\bstop\b[\s.,!]*(?:i'?m\s+|i\s+am\s+)?not\s+interested",
    r"\b(?:don'?t|do\s+not|dont|never)\s+(?:ever\s+)?(?:contact|call|message|text|email|whatsapp|disturb|bother|ping)\s+(?:me|us|again)\b",
    r"\bunsubscribe\b",
    r"\bopt[\s-]?out\b",
    r"\bremove\s+(?:me|my\s+(?:number|name|email))\b",
    r"\bno\s+(?:more|further)\s+(?:messages?|calls?|contact|communication|texts?|emails?)\b",
    r"\bleave\s+me\s+alone\b",
    # A little Hinglish, because many customers write that way. Each rule needs a CONTACT word
    # ("call", "message"...) before "mat"/"band": "tension mat karo" or "jaldi mat karo" are
    # everyday phrases, and treating them as opt-outs would silently lose the customer for good.
    r"\b(?:call|calls|phone|message|messages|msg|sms|text|whatsapp|contact)\s+(?:\w+\s+)?"
    r"(?:mat|na|nahi|nahin)\s+(?:karo|karna|kijiye|kariye|bhejo|bhejna|bhejiye)\b",
    r"\b(?:call|calls|message|messages|msg|sms|whatsapp)\s+(?:\w+\s+)?band\s+(?:karo|kijiye|kariye|kar\s+do)\b",
    r"\bpareshan\s+(?:mat|na)\s+(?:karo|kijiye|kariye)\b",
]
_OPT_OUT_RE = re.compile("|".join(f"(?:{p})" for p in _OPT_OUT_PATTERNS), re.IGNORECASE)


def is_opt_out(text: str) -> bool:
    return bool(_OPT_OUT_RE.search(text or ""))


# --------------------------------------------------------------- heuristics
_RULES = [  # order matters: the first match wins, so the most important intents come first
    (Intent.COMPLAINT, r"consumer court|lawyer|legal action|\bpolice\b|\bcomplain\w*|\bcheated\b|worst (?:service|company|experience)|useless people"),
    # A clear "no" to the sale. "not interested in the battery" is NOT this (that is a product choice),
    # hence the look-ahead. Unlike an opt-out, the person may still write to us and get answers.
    (Intent.NOT_INTERESTED, r"\bnot interested\b(?!\s+in\b)|no,? thanks|no thank you|\b(?:don'?t|do not) want (?:it|solar|this)\b|"
                            r"not (?:looking|going) (?:for|to go)|already (?:installed|bought|got) (?:solar|it|one|a system)|"
                            r"decided against|going with (?:another|the other|someone else)"),
    (Intent.DISCOUNT_REQUEST, r"discount|% ?off|\boff\b.*\b(?:price|cost)|reduce (?:the )?price|lower (?:the )?price|best price|negotiat"),
    (Intent.COMPARING_COMPETITOR, r"another company|other company|competitor|someone else|other vendor|elsewhere|quoted me|cheaper (?:from|at|than)|\bvs\b"),
    (Intent.READY_TO_BUY, r"let'?s (?:do|go|proceed)|go ahead|\bproceed\b|\bbook (?:it|now|the)\b|ready to (?:buy|book|pay)|send (?:the )?payment|pay the token|i'?ll take"),
    (Intent.CALLBACK_REQUEST, r"call me|call back|callback|ring me|give me a call|contact me (?:on|at|tomorrow|later)|talk (?:to|with) (?:someone|a person|human)"),
    (Intent.OBJECTION, r"too expensive|\bexpensive\b|\bcostly\b|too much|out of (?:my )?budget|can'?t afford|not worth|scam|trust"),
    (Intent.UNDECIDED, r"think about|not sure|\bmaybe\b|let me (?:discuss|decide|check|think)|need (?:some )?time|discuss (?:it )?(?:at home|with)|decide later"),
    (Intent.PRICE_QUESTION, r"\bprice\b|\bcost\b|how much|\brate\b|\bquote\b|\bemi\b"),
    (Intent.PRODUCT_QUESTION, r"warranty|monsoon|rain|install|subsidy|battery|\bkw\b|panel|inverter|net ?metering|maintenance|roof|work\b|how long"),
    (Intent.SMALL_TALK, r"^\W*(?:hi|hello|hey|hii+|good (?:morning|afternoon|evening)|thanks?|thank you|ok(?:ay)?)\W*$"),
]
# Words like "not" and "no" are left out on purpose: "I'm not sure yet" is hesitation, not anger,
# and we must never rush an undecided customer to a human.
_POS = {"great", "good", "nice", "interested", "love", "perfect", "thanks", "thank", "happy", "excellent", "awesome", "yes"}
_NEG = {"bad", "worst", "angry", "annoyed", "useless", "terrible", "pathetic", "disappointed", "irritated"}
_ANGRY = {"fraud", "cheated", "pathetic", "worst", "useless", "furious", "disgusting", "harassing", "harassment", "rubbish"}


def heuristic_intent(text: str) -> Intent:
    if is_opt_out(text):
        return Intent.OPT_OUT
    t = (text or "").lower()
    for intent, pattern in _RULES:
        if re.search(pattern, t):
            return intent
    return Intent.UNKNOWN


def heuristic_sentiment(text: str) -> float:
    words = re.findall(r"[a-z']+", (text or "").lower())
    pos = sum(w in _POS for w in words)
    neg = sum(w in _NEG for w in words)
    angry = sum(w in _ANGRY for w in words)
    if not (pos or neg or angry):
        return 0.0
    score = (pos - neg - 2 * angry) / max(1, pos + neg + 2 * angry)
    return max(-1.0, min(1.0, round(score, 2)))


# --------------------------------------------------------------- classifier
@dataclass
class Classification:
    intent: Intent
    sentiment: float
    cost_usd: float = 0.0
    source: str = "heuristic"        # "llm" or "heuristic"


_PROMPT = (
    "You label one customer message sent to a rooftop-solar sales assistant.\n"
    "Intents: " + ", ".join(i.value for i in Intent) + ".\n"
    'Reply with JSON only: {"intent": "<one intent>", "sentiment": <number from -1 (angry) to 1 (happy)>}.'
)


class IntentClassifier:
    def __init__(self, llm: Optional[LLMClient] = None, model: str = ""):
        self.llm, self.model = llm, model

    def classify(self, text: str, recent: Optional[list[str]] = None) -> Classification:
        fallback = Classification(heuristic_intent(text), heuristic_sentiment(text))
        if self.llm is None:
            return fallback
        context = "\n".join((recent or [])[-3:])
        try:
            resp = self.llm.complete(system=_PROMPT, model=self.model, max_tokens=60,
                                     messages=[{"role": "user", "content": f"Recent chat:\n{context}\n\nMessage:\n{text}"}])
            match = re.search(r"\{.*\}", resp.text, re.DOTALL)
            data = json.loads(match.group(0)) if match else {}
            intent = Intent(data["intent"])
            sentiment = max(-1.0, min(1.0, float(data["sentiment"])))
            return Classification(intent, sentiment, resp.cost_usd, "llm")
        except (LLMError, KeyError, ValueError, TypeError, json.JSONDecodeError) as e:
            # Model down or rambling: rules still give a usable answer.
            log.warning("classifier model failed (%s); using rules -> %s", type(e).__name__, fallback.intent.value)
            return fallback
