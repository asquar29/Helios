# SunPeak Solar AI sales agent: one container = web app + follow-up scheduler + daily report.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    DATA_DIR=/data DATABASE_URL=sqlite:////data/sunpeak.db PORT=8000

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
RUN useradd --create-home app && mkdir -p /data && chown -R app /data /app
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request,os; urllib.request.urlopen(f'http://localhost:{os.environ.get(\"PORT\",\"8000\")}/healthz', timeout=4)"
# ONE worker on purpose: the scheduler lives in the process. More workers would each run it
# (claim_followup() would still stop double sends, but the daily report would go out twice).
CMD ["sh", "-c", "uvicorn webapp:app --host 0.0.0.0 --port ${PORT} --workers 1 --proxy-headers"]
