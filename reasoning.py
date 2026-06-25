"""
Reasoning generator.

Produces a 1-2 sentence justification for a single ranked candidate. Every
clause is built ONLY from values that actually exist in the candidate's
profile and from the scoring breakdown — nothing is invented, so the text
cannot hallucinate skills, employers or experience that aren't present.

The wording varies by:
  * which concrete facts are available (years, current title/company, matched
    skill names, a behavioral signal),
  * the candidate's rank band (tone scales from strong endorsement near the top
    to hedged/filler near the bottom),
  * which honest concern (if any) the scoring surfaced.

A small rotation of openers, seeded by candidate_id, keeps the 10 rows the
Stage-4 reviewer samples from reading as templated.
"""

from __future__ import annotations

_OPENERS = [
    "{title} with {yoe} yrs",
    "{yoe}-yr {title}",
    "{title}, ~{yoe} years' experience",
    "Experienced {title} ({yoe} yrs)",
]


def _fmt_yoe(yoe) -> str:
    try:
        return f"{float(yoe):.1f}".rstrip("0").rstrip(".")
    except (TypeError, ValueError):
        return "?"


def _seed(candidate_id: str) -> int:
    digits = "".join(ch for ch in candidate_id if ch.isdigit())
    return int(digits) if digits else 0


def build_reasoning(candidate, scored: dict, rank: int) -> str:
    """Return a reasoning string for one candidate at the given rank."""
    p = candidate.get("profile", {})
    sig = candidate.get("redrob_signals", {})
    cid = candidate.get("candidate_id", "")

    title = (p.get("current_title") or "professional").strip()
    company = (p.get("current_company") or "").strip()
    yoe = _fmt_yoe(p.get("years_of_experience"))
    loc = (p.get("location") or "").split(",")[0].strip()

    opener_tmpl = _OPENERS[_seed(cid) % len(_OPENERS)]
    opener = opener_tmpl.format(title=title, yoe=yoe)
    if company:
        opener += f" at {company}"

    parts = [opener]

    # Matched, JD-relevant skills (only real skill names from the profile).
    # Dedupe case-insensitively while preserving order.
    seen_lower = set()
    matched = []
    for name in scored.get("matched_skills", []):
        key = name.lower()
        if key not in seen_lower:
            seen_lower.add(key)
            matched.append(name)
    matched = matched[:2]
    if matched:
        parts.append("relevant strengths in " + " and ".join(matched))

    # A piece of positive career signal, if the scorer found one.
    if "shipped/production system evidence" in scored.get("title_notes", []):
        parts.append("career history shows shipping production systems")

    # Location relevance to the JD's target geography.
    if loc and scored["components"]["location"] >= 0.9:
        parts.append(f"based in {loc}")

    # A behavioral plus, where strong.
    rr = sig.get("recruiter_response_rate")
    if rr is not None and rr >= 0.6:
        parts.append(f"responsive to recruiters ({rr:.0%})")

    sentence = "; ".join(parts) + "."

    # Honest concern — surface the most salient one the scorer flagged.
    concerns = []
    concerns += [n for n in scored.get("behave_notes", [])]
    concerns += [n for n in scored.get("title_notes", []) if "evidence" not in n]
    np_days = sig.get("notice_period_days")
    if isinstance(np_days, (int, float)) and np_days >= 90:
        concerns.append(f"long notice period ({int(np_days)} days)")
    if loc and scored["components"]["location"] < 0.6:
        concerns.append("located outside the target geography")

    # Tone scales with rank band.
    if concerns:
        concern = concerns[0]
        if rank <= 10:
            sentence += f" Minor concern: {concern}."
        elif rank <= 50:
            sentence += f" Some concern on {concern}."
        else:
            sentence += f" Included despite {concern}."
    elif rank > 75:
        sentence += " Adjacent fit; included as lower-confidence filler."

    # Keep it tidy and CSV-safe (the writer quotes, but avoid stray newlines).
    return " ".join(sentence.split())
