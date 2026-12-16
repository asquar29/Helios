"""Test settings that must apply before any project module is imported.

Logs from test runs go to a throwaway folder (not ./logs), and the console only shows warnings,
so `pytest -q` output stays readable.
"""
import os
import tempfile

os.environ.setdefault("LOG_DIR", tempfile.mkdtemp(prefix="sunpeak-test-logs-"))
os.environ.setdefault("LOG_CONSOLE_QUIET", "1")
