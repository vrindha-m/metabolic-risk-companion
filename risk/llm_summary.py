"""Optional LLM-written summary. Falls back to the template summary on any problem."""
import os

MODEL = os.environ.get("ANTHROPIC_MODEL", "claude-haiku-5-5")

SYSTEM = (
    "You write a short, plain-language health risk summary for a layperson. "
    "Use ONLY the facts given. Do not add numbers, diagnoses or medicines. "
    "3 to 4 sentences, calm tone, end with a suggestion to talk to a doctor. "
    "This is a screening aid, not a diagnosis."
)


def _facts(level, score, p_cvd, p_dia, cvd_d, dia_d, crit, autonomic):
    met = sum(c["met"] for c in crit)
    lines = [
        f"Combined risk level: {level} ({score * 100:.0f}/100)",
        f"Heart risk: {p_cvd * 100:.0f}%; main factors: " + ", ".join(d["label"] for d in cvd_d),
        f"Diabetes risk: {p_dia * 100:.0f}%; main factors: " + ", ".join(d["label"] for d in dia_d),
        f"Metabolic syndrome checks above limit: {met} of {len(crit)}",
    ]
    if autonomic is not None:
        lines.append(f"Wearable body-stress index (0-1): {autonomic:.2f}")
    return "\n".join(lines)


def summarize(level, score, p_cvd, p_dia, cvd_d, dia_d, crit, autonomic, fallback):
    if not os.environ.get("ANTHROPIC_API_KEY"):
        return fallback
    try:
        import anthropic
        client = anthropic.Anthropic(timeout=8.0, max_retries=1)
        msg = client.messages.create(
            model=MODEL, max_tokens=300, system=SYSTEM,
            messages=[{"role": "user",
                       "content": _facts(level, score, p_cvd, p_dia, cvd_d, dia_d, crit, autonomic)}],
        )
        text = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text").strip()
        return text or fallback
    except Exception:
        return fallback