import sys
import types

from risk import llm_summary

ARGS = ("low", 0.2, 0.1, 0.1, [{"label": "age"}], [{"label": "BMI"}], [{"met": 1}], None)


def test_no_key_returns_fallback(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    assert llm_summary.summarize(*ARGS, fallback="template") == "template"


def test_api_error_returns_fallback(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "dummy")

    def boom(*a, **k):
        raise RuntimeError("down")

    fake = types.SimpleNamespace(Anthropic=boom)
    monkeypatch.setitem(sys.modules, "anthropic", fake)
    assert llm_summary.summarize(*ARGS, fallback="template") == "template"