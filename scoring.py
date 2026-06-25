"""
Scoring logic for the Redrob candidate ranker.

The score for one candidate is built from transparent, independently-inspectable
components, then combined:

    raw_fit = (w_skill   * skill_match
             + w_title   * title_career_fit
             + w_exp      * experience_fit
             + w_loc      * location_fit
             + w_edu      * education_fit)

    score   = raw_fit * behavioral_modifier * honeypot_kill_switch

Design intent (straight from the job description and the spec):

  * Title & career history outweigh the raw skills list. A profile that lists
    every AI keyword but whose career is "Marketing Manager" is NOT a fit.
  * Skills only count when backed by endorsements / duration (keyword stuffers
    list skills with 0 duration and 0 endorsements).
  * Behavioral signals act as a multiplier: a perfect-on-paper candidate who
    has not logged in for months, or never replies to recruiters, is not
    actually hireable and is down-weighted.
  * ~80 honeypots have subtly impossible profiles. The kill switch drives their
    score to near zero so they cannot reach the top ranks.

All component functions return a float in roughly [0, 1] (the behavioral
modifier is centered near 1.0). Nothing here touches the network or a GPU.
"""

from __future__ import annotations

import datetime as _dt
import math
import re

# Date the dataset is anchored to (used for "recency" of activity). Matches the
# submission window; tune if the pool is regenerated.
TODAY = _dt.date(2026, 6, 25)

# Component weights. Title/career is deliberately the heaviest single signal.
W_SKILL = 0.30
W_TITLE = 0.38
W_EXP = 0.14
W_LOC = 0.10
W_EDU = 0.08

# Ideal experience band from the JD: 5-9 years, ideal 6-8.
EXP_IDEAL_LOW = 6.0
EXP_IDEAL_HIGH = 8.0
EXP_SIGMA = 2.6

# --------------------------------------------------------------------------- #
# Skill ontology — grouped by JD importance. Keys are canonical buckets; values
# are lowercase substrings that identify the skill. A candidate gets credit per
# bucket (capped), so listing ten near-synonyms in one bucket does not stack.
# --------------------------------------------------------------------------- #
SKILL_ONTOLOGY = {
    # "Things you absolutely need"
    "embeddings_retrieval": (
        1.0,
        [
            "embedding", "sentence-transformer", "sentence transformers", "bge",
            "e5 ", "retrieval", "semantic search", "rag", "dense retrieval",
            "information retrieval", "nearest neighbor", "ann ",
        ],
    ),
    "vector_db": (
        1.0,
        [
            "pinecone", "weaviate", "qdrant", "milvus", "faiss", "opensearch",
            "elasticsearch", "vector database", "vector db", "vector search",
            "hybrid search", "bm25",
        ],
    ),
    "ranking_eval": (
        1.0,
        [
            "ranking", "learning to rank", "learning-to-rank", "ltr",
            "ndcg", "mrr", "map@", "recommendation", "recommender",
            "recsys", "ab test", "a/b test", "evaluation framework",
            "offline evaluation", "relevance",
        ],
    ),
    "python": (0.7, ["python", "pytorch", "numpy", "pandas", "scikit"]),
    "nlp": (
        0.85,
        ["nlp", "natural language", "transformer", "bert", "llm",
         "language model", "text classification", "ner ", "tokeniz"],
    ),
    # "Nice to have"
    "llm_finetune": (
        0.6,
        ["fine-tun", "fine tun", "finetun", "lora", "qlora", "peft",
         "instruction tun"],
    ),
    "ltr_models": (0.5, ["xgboost", "lightgbm", "gradient boost", "catboost"]),
    "mlops": (
        0.4,
        ["mlflow", "weights & biases", "wandb", "airflow", "kubernetes",
         "docker", "spark", "inference optimization", "triton", "onnx",
         "bentoml", "ray "],
    ),
}

PROFICIENCY_WEIGHT = {
    "beginner": 0.35,
    "intermediate": 0.6,
    "advanced": 0.85,
    "expert": 1.0,
}

# Career / title signals.
ENG_TITLE_TERMS = [
    "engineer", "scientist", "developer", "ml ", "machine learning",
    "applied scientist", "research engineer", "data scientist",
    "software", "architect", "platform", "backend", "infrastructure",
    "search", "ranking", "recommendation",
]
# Titles that, when current, indicate a non-engineering role (a JD trap).
NON_ENG_TITLE_TERMS = [
    "marketing", "sales", "hr ", "human resource", "recruit", "talent",
    "content writer", "copywriter", "operations manager", "account manager",
    "business development", "customer success", "product marketing",
    "social media", "brand ", "community manager", "project manager",
    "program manager", "finance", "accountant", "designer", "ux ", "ui ",
    "support", "administrator", "teacher", "trainer",
]
# Adjacent-but-wrong specialisms (JD: CV/speech/robotics without NLP/IR).
OFF_DOMAIN_TERMS = [
    "computer vision", "image classification", "object detection",
    "speech recognition", "tts", "text-to-speech", "robotics", "slam",
    "autonomous", "gans", "image generation",
]
# Services-only companies (JD: entirely-services careers are not a fit).
SERVICES_COMPANIES = [
    "tcs", "tata consultancy", "infosys", "wipro", "accenture", "cognizant",
    "capgemini", "hcl", "tech mahindra", "mindtree", "ltimindtree",
    "mphasis", "deloitte", "ibm global",
]
# Evidence of shipping a real system (rewarded in description text).
SHIPPED_SYSTEM_TERMS = [
    "ranking system", "search system", "recommendation system", "recommender",
    "retrieval system", "shipped", "deployed to production", "in production",
    "a/b test", "production", "at scale", "real users", "served",
]
RESEARCH_ONLY_TERMS = [
    "phd researcher", "research scholar", "postdoc", "academic", "publication",
    "research lab", "research only",
]
PRODUCT_LOCATIONS = [
    "pune", "noida", "hyderabad", "mumbai", "delhi", "ncr", "gurgaon",
    "gurugram", "bangalore", "bengaluru",
]


def _text_of(candidate) -> str:
    """Concatenate the free-text fields once, lowercased, for substring scans."""
    p = candidate.get("profile", {})
    parts = [p.get("headline", ""), p.get("summary", "")]
    for job in candidate.get("career_history", []):
        parts.append(job.get("title", ""))
        parts.append(job.get("description", ""))
    return " ".join(parts).lower()


# --------------------------------------------------------------------------- #
# Component scores
# --------------------------------------------------------------------------- #
def skill_match(candidate) -> tuple[float, list[str]]:
    """
    Score the candidate's skills against the JD ontology, weighting each skill
    by proficiency and a trust multiplier from endorsements + duration. Returns
    (score in [0,1], list of canonical buckets matched) — the bucket list feeds
    the reasoning generator.
    """
    skills = candidate.get("skills", [])
    assess = candidate.get("redrob_signals", {}).get("skill_assessment_scores", {}) or {}

    bucket_best: dict[str, float] = {}
    matched_names: dict[str, str] = {}

    for sk in skills:
        name = (sk.get("name") or "").lower()
        if not name:
            continue
        prof = PROFICIENCY_WEIGHT.get(sk.get("proficiency", ""), 0.4)
        endorsements = sk.get("endorsements", 0) or 0
        dur = sk.get("duration_months", 0) or 0

        # Trust multiplier: a claimed skill with no track record is discounted
        # hard (this is what catches keyword stuffers). Saturates as evidence
        # accumulates.
        trust = 0.35 + 0.45 * (1 - math.exp(-endorsements / 15.0)) \
                     + 0.20 * (1 - math.exp(-dur / 24.0))
        # Independent Redrob assessment, if present, can boost a verified skill.
        a = assess.get(sk.get("name", ""))
        if a is not None:
            trust *= 0.6 + 0.4 * (a / 100.0)

        value = prof * min(trust, 1.0)

        for bucket, (weight, terms) in SKILL_ONTOLOGY.items():
            if any(t in name for t in terms):
                contrib = value * weight
                if contrib > bucket_best.get(bucket, 0.0):
                    bucket_best[bucket] = contrib
                    matched_names[bucket] = sk.get("name", "")

    if not bucket_best:
        return 0.0, []

    # Sum buckets, normalise by the achievable weight of the core buckets so a
    # broad-but-relevant profile lands near 1.0. Reward breadth across the
    # "must have" buckets specifically.
    core = ("embeddings_retrieval", "vector_db", "ranking_eval", "python", "nlp")
    core_hit = sum(bucket_best.get(b, 0.0) for b in core)
    extra = sum(v for b, v in bucket_best.items() if b not in core)
    raw = core_hit + 0.5 * extra
    score = 1 - math.exp(-raw / 2.2)  # diminishing returns, in [0,1)

    # Order matched buckets by contribution for reasoning.
    ordered = sorted(matched_names.items(), key=lambda kv: -bucket_best[kv[0]])
    return score, [n for _, n in ordered if n]


def title_career_fit(candidate) -> tuple[float, list[str]]:
    """
    The decisive component. Rewards engineering/applied-ML titles at product
    companies and evidence of shipping ranking/search/recsys; penalises
    non-engineering current roles, services-only careers, off-domain
    specialisms and pure-research backgrounds. Returns (score, notes).
    """
    p = candidate.get("profile", {})
    hist = candidate.get("career_history", [])
    text = _text_of(candidate)
    notes: list[str] = []

    current_title = (p.get("current_title") or "").lower()

    # Base from current title.
    if any(t in current_title for t in NON_ENG_TITLE_TERMS):
        base = 0.12
        notes.append("non-engineering current title")
    elif any(t in current_title for t in ENG_TITLE_TERMS):
        base = 0.75
    else:
        base = 0.4

    # Strong bonus for an ML/AI-flavoured engineering current title.
    if re.search(r"(machine learning|ml |applied scientist|ai engineer|"
                 r"research engineer|data scientist|search|ranking|"
                 r"recommendation|nlp)", current_title):
        base = max(base, 0.9)

    score = base

    # Shipped-a-system evidence in career descriptions.
    shipped = sum(1 for t in SHIPPED_SYSTEM_TERMS if t in text)
    if shipped:
        score += min(0.18, 0.05 * shipped)
        notes.append("shipped/production system evidence")

    # Product-company history (any non-services employer counts positively).
    companies = [(j.get("company") or "").lower() for j in hist]
    companies.append((p.get("current_company") or "").lower())
    services_hits = sum(
        1 for c in companies if c and any(s in c for s in SERVICES_COMPANIES)
    )
    n_companies = max(1, len([c for c in companies if c]))
    if services_hits == n_companies:
        # Entire career in services firms -> JD says not a fit.
        score *= 0.45
        notes.append("entirely services-company career")
    elif services_hits:
        score *= 0.9

    # Off-domain specialism (CV/speech/robotics) without NLP/IR signal.
    has_nlp_ir = any(
        t in text for t in
        ["nlp", "retrieval", "ranking", "search", "embedding", "language model",
         "recommendation"]
    )
    off_domain = sum(1 for t in OFF_DOMAIN_TERMS if t in text)
    if off_domain >= 2 and not has_nlp_ir:
        score *= 0.5
        notes.append("off-domain (CV/speech) without NLP/IR")

    # Pure research with no production signal.
    if any(t in text for t in RESEARCH_ONLY_TERMS) and not shipped:
        score *= 0.55
        notes.append("research-leaning, limited production signal")

    return max(0.0, min(score, 1.0)), notes


def experience_fit(candidate) -> float:
    """Gaussian bell centred on the JD's 6-8 yr ideal (5-9 acceptable)."""
    yoe = candidate.get("profile", {}).get("years_of_experience", 0) or 0
    if yoe <= 0:
        return 0.0
    center = (EXP_IDEAL_LOW + EXP_IDEAL_HIGH) / 2.0
    return math.exp(-((yoe - center) ** 2) / (2 * EXP_SIGMA ** 2))


def location_fit(candidate) -> float:
    """Boost candidates in/near the target cities or willing to relocate."""
    p = candidate.get("profile", {})
    loc = (p.get("location") or "").lower()
    country = (p.get("country") or "").lower()
    sig = candidate.get("redrob_signals", {})
    relocate = bool(sig.get("willing_to_relocate"))

    if any(c in loc for c in PRODUCT_LOCATIONS):
        return 1.0
    if "india" in country:
        return 0.8 if relocate else 0.6
    # Outside India: JD says case-by-case, no visa sponsorship.
    return 0.45 if relocate else 0.2


def education_fit(candidate) -> float:
    """Minor contribution from best institution tier."""
    tier_score = {"tier_1": 1.0, "tier_2": 0.75, "tier_3": 0.5,
                  "tier_4": 0.3, "unknown": 0.4}
    best = 0.0
    for ed in candidate.get("education", []) or []:
        best = max(best, tier_score.get(ed.get("tier", "unknown"), 0.4))
    return best if best else 0.4


# --------------------------------------------------------------------------- #
# Behavioral modifier
# --------------------------------------------------------------------------- #
def _parse_date(s):
    try:
        return _dt.date.fromisoformat(s)
    except (ValueError, TypeError):
        return None


def behavioral_modifier(candidate) -> tuple[float, list[str]]:
    """
    Multiplicative modifier in roughly [0.3, 1.15] capturing whether the
    candidate is actually reachable/hireable. Returns (modifier, notes).
    """
    sig = candidate.get("redrob_signals", {})
    notes: list[str] = []
    m = 1.0

    # Recency of activity.
    last = _parse_date(sig.get("last_active_date"))
    if last:
        days = (TODAY - last).days
        if days <= 30:
            m *= 1.10
        elif days <= 90:
            m *= 1.0
        elif days <= 180:
            m *= 0.8
            notes.append("inactive 3-6 months")
        else:
            m *= 0.55
            notes.append(f"inactive ~{days // 30} months")

    # Responsiveness to recruiters.
    rr = sig.get("recruiter_response_rate")
    if rr is not None:
        m *= 0.6 + 0.5 * rr  # 0.6 .. 1.1
        if rr < 0.2:
            notes.append(f"low recruiter response rate ({rr:.0%})")

    # Open to work.
    if sig.get("open_to_work_flag") is False:
        m *= 0.7
        notes.append("not marked open-to-work")

    # Recruiter demand and interview reliability.
    saved = sig.get("saved_by_recruiters_30d", 0) or 0
    m *= 1.0 + min(0.08, saved / 100.0)
    icr = sig.get("interview_completion_rate")
    if icr is not None and icr < 0.5:
        m *= 0.85
        notes.append("low interview completion rate")

    # Profile completeness as a mild trust factor.
    pcs = sig.get("profile_completeness_score")
    if pcs is not None and pcs < 50:
        m *= 0.9

    return max(0.25, min(m, 1.2)), notes


# --------------------------------------------------------------------------- #
# Honeypot / impossibility detector
# --------------------------------------------------------------------------- #
def honeypot_factor(candidate) -> tuple[float, list[str]]:
    """
    Detect subtly-impossible profiles. Returns (factor, reasons). factor is
    ~0.03 when a hard impossibility is found, else 1.0. Soft inconsistencies
    apply a partial penalty.
    """
    reasons: list[str] = []
    p = candidate.get("profile", {})
    hist = candidate.get("career_history", []) or []
    skills = candidate.get("skills", []) or []
    yoe = p.get("years_of_experience", 0) or 0

    hard = False

    # 1. Tenure at a single role exceeding plausible company existence, or
    #    summed tenure far exceeding stated years of experience.
    total_months = sum((j.get("duration_months") or 0) for j in hist)
    if yoe > 0 and total_months > (yoe + 2) * 12 * 1.15:
        hard = True
        reasons.append("summed tenure exceeds stated experience")

    # 2. First job start vs years of experience.
    starts = [_parse_date(j.get("start_date")) for j in hist]
    starts = [d for d in starts if d]
    if starts and yoe > 0:
        earliest = min(starts)
        career_years = (TODAY - earliest).days / 365.25
        if yoe > career_years + 2.5:
            hard = True
            reasons.append("experience predates earliest job by years")

    # 3. "Expert"/"advanced" skills with zero duration — impossible mastery.
    zero_dur_expert = sum(
        1 for s in skills
        if s.get("proficiency") in ("expert", "advanced")
        and (s.get("duration_months") or 0) == 0
    )
    if zero_dur_expert >= 3:
        hard = True
        reasons.append(f"{zero_dur_expert} advanced/expert skills with 0 months used")

    # 4. A single role whose duration exceeds the gap to today implausibly, e.g.
    #    is_current with start in the future, or duration longer than since start.
    for j in hist:
        sd = _parse_date(j.get("start_date"))
        dur = j.get("duration_months") or 0
        if sd:
            if sd > TODAY:
                hard = True
                reasons.append("job starts in the future")
            months_since = (TODAY.year - sd.year) * 12 + (TODAY.month - sd.month)
            if dur > months_since + 3:
                hard = True
                reasons.append("role duration exceeds time since it started")

    if hard:
        return 0.03, reasons

    return 1.0, reasons


# --------------------------------------------------------------------------- #
# Top-level
# --------------------------------------------------------------------------- #
def score_candidate(candidate) -> dict:
    """
    Compute the final score plus all intermediate signals (kept for the
    reasoning generator and for debugging / defend-your-work review).
    """
    skill_s, matched_skills = skill_match(candidate)
    title_s, title_notes = title_career_fit(candidate)
    exp_s = experience_fit(candidate)
    loc_s = location_fit(candidate)
    edu_s = education_fit(candidate)

    raw_fit = (W_SKILL * skill_s
               + W_TITLE * title_s
               + W_EXP * exp_s
               + W_LOC * loc_s
               + W_EDU * edu_s)

    behave_m, behave_notes = behavioral_modifier(candidate)
    honey_f, honey_reasons = honeypot_factor(candidate)

    final = raw_fit * behave_m * honey_f

    return {
        "score": final,
        "components": {
            "skill": skill_s,
            "title_career": title_s,
            "experience": exp_s,
            "location": loc_s,
            "education": edu_s,
            "behavioral_modifier": behave_m,
            "honeypot_factor": honey_f,
        },
        "matched_skills": matched_skills,
        "title_notes": title_notes,
        "behave_notes": behave_notes,
        "honey_reasons": honey_reasons,
    }
