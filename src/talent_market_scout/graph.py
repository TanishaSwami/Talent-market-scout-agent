import json
import os
import re
import urllib.parse
import urllib.request
from collections import Counter

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from .schemas import Analysis, HiringRequest, Insight, MarketBrief, Posting, PostingSkillEvidence, ScoutState, SearchPlan

load_dotenv()
llm = ChatGroq(model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"), temperature=0)


def intake(state: ScoutState):
    req = llm.with_structured_output(
        HiringRequest,
        method="json_schema",
    ).invoke(
        "Extract the hiring request fields from the user's text:\n"
        "- role: the job role, excluding seniority words\n"
        "- location: city, region, and country if stated\n"
        "- seniority: such as intern, entry-level, junior, mid-level, senior, or staff; "
        "extract it when stated, otherwise null\n"
        "- work_mode: remote, hybrid, or on-site when stated; otherwise null\n"
        "- desired_skills: skills explicitly requested, otherwise an empty list\n"
        "- currency: currency if stated, otherwise null\n"
        "- date_range_days: number of days if stated, otherwise 90\n"
        "- target_postings: requested number if stated, otherwise 30\n"
        "Do not ask questions. Preserve unstated optional values as null or empty lists.\n"
        f"User request: {state['raw_request']}"
    )
    return {"request": req}

def clarify(state: ScoutState):
    req = state["request"]
    questions = []
    # Keep clarification deterministic so the graph can always skip a clear request without
    # relying on the LLM to emit a tool call just to return an empty question list.
    if not req.location:
        questions.insert(0, "Which city or area and country should I search? (location: your answer)")
    if not req.role:
        questions.insert(0, "What job role should I search for? (role: your answer)")
    elif req.role.strip().casefold() in {"engineer", "developer", "programmer", "analyst", "designer"}:
        questions.append(f"What kind of {req.role} do you mean (for example, software, civil, or mechanical)? (role: your answer)")
    broad_places = {"texas", "california", "new york", "florida", "united states", "usa", "canada", "india", "uk", "united kingdom"}
    if req.location and req.location.strip().casefold() in broad_places:
        questions.append(f"Should I search all of {req.location}, or a specific city/area? (location: your answer)")
    if not req.seniority:
        questions.append("What seniority should I target (junior, mid-level, senior, staff, or any)? (seniority: your answer)")
    if not req.work_mode:
        questions.append("What work mode should I target (remote, hybrid, on-site, or any)? (work_mode: your answer)")
    if not req.desired_skills:
        questions.append("Which skills should I prioritize, or should I consider any skills? (desired_skills: comma-separated list or any)")
    questions = questions[:3]
    if not questions:
        return {"clarification_questions": [], "questions_asked": []}
    answers = interrupt({"type": "clarification", "questions": questions,
                         "current_request": req.model_dump()})
    answers = answers if isinstance(answers, dict) else {}
    updates = {k: answers.get(k, v) for k, v in {
        "role": req.role, "location": req.location, "seniority": req.seniority,
        "work_mode": req.work_mode, "currency": req.currency}.items()}
    if "desired_skills" in answers:
        skill_text = str(answers["desired_skills"]).strip()
        updates["desired_skills"] = [] if skill_text.casefold() in {"", "any", "none"} else [
            item.strip() for item in skill_text.split(",") if item.strip()
        ]
    updated = req.model_copy(update=updates)
    if not updated.role or not updated.location:
        raise ValueError("Both role and location are required. Resume with role: ... and location: ...")
    return {"request": updated, "clarification_questions": questions,
            "questions_asked": questions,
            "clarification_answers": {str(k): str(v) for k, v in answers.items()}}


def plan(state: ScoutState):
    if not state["request"].role or not state["request"].location:
        raise ValueError("Role and location must be supplied before planning a search.")
    p = llm.with_structured_output(SearchPlan, method="json_schema").invoke(
        "Create 3 to 5 concise job-title search variants. Do not put location, country, work mode, "
        "currency, date range, or target count in title_variants. Include seniority and desired "
        "skills only when provided. Set location_query to the requested location. Copy the request's "
        "date range and target count.\n" + state["request"].model_dump_json())
    return {"search_plan": p, "search_attempt": 0, "search_notes": [], "postings": []}


def fetch(state: ScoutState):
    p, attempt = state["search_plan"], state.get("search_attempt", 0)
    app_id, app_key = os.getenv("ADZUNA_APP_ID"), os.getenv("ADZUNA_APP_KEY")
    country = os.getenv("ADZUNA_COUNTRY", "us").lower()
    if not app_id or not app_key:
        raise RuntimeError("Set ADZUNA_APP_ID and ADZUNA_APP_KEY in .env before searching.")
    # Broaden progressively across three calls: all variants, core title, then general role terms.
    variants = p.title_variants[:5]
    what = variants[0] if attempt == 0 else (variants[min(attempt, len(variants)-1)] if variants else "")
    params = {"app_id": app_id, "app_key": app_key, "results_per_page": 50,
              "what": what, "where": p.location_query, "max_days_old": p.date_range_days,
              "sort_by": "date", "content-type": "application/json"}
    requested_skills = state["request"].desired_skills
    if requested_skills:
        # Keep the role in `what`; `what_or` asks Adzuna to match any preferred skill keyword.
        params["what_or"] = " ".join(requested_skills)
    elif attempt == 0 and len(variants) > 1:
        params["what_or"] = " ".join(variants[1:])
    if attempt == 2:
        params.pop("max_days_old", None)
    url = f"https://api.adzuna.com/v1/api/jobs/{country}/search/1?{urllib.parse.urlencode(params)}"
    request = urllib.request.Request(url, headers={"Accept": "application/json", "User-Agent": "TalentMarketScout/0.1"})
    with urllib.request.urlopen(request, timeout=30) as response:
        raw = json.loads(response.read().decode("utf-8")).get("results", [])
    found = []
    for row in raw:
        location = row.get("location", {}).get("display_name", p.location_query)
        company = row.get("company", {}).get("display_name", "Unknown employer")
        salary = row.get("salary_min")
        salary_max = row.get("salary_max")
        # Adzuna's public search response provides annualized salary numbers where available.
        found.append(Posting(title=row.get("title", "Untitled"), employer=company, location=location,
            url=row.get("redirect_url") or row.get("adref") or "", description=row.get("description", ""),
            posted_date=row.get("created"), salary_min=salary, salary_max=salary_max,
            salary_currency=None, salary_period="year" if salary is not None or salary_max is not None else None,
            skills=[]))
    # Adzuna API search doesn't consistently expose currency in the listing result; do not guess it.
    if os.getenv("ADZUNA_CURRENCY"):
        found = [x.model_copy(update={"salary_currency": os.getenv("ADZUNA_CURRENCY").upper()}) for x in found]
    urls = {x.url.rstrip("/").casefold() for x in state.get("postings", [])}
    fps = {(x.title.casefold(), x.employer.casefold(), x.location.casefold()) for x in state.get("postings", [])}
    merged = list(state.get("postings", []))
    for x in found:
        fp = (x.title.casefold(), x.employer.casefold(), x.location.casefold())
        if x.url.rstrip("/").casefold() not in urls and fp not in fps:
            merged.append(x); urls.add(x.url.rstrip("/").casefold()); fps.add(fp)
    notes = state.get("search_notes", []) + [f"Pass {attempt + 1}: {len(found)} candidates, {len(merged)} unique."]
    return {"postings": merged, "search_attempt": attempt + 1, "search_notes": notes}


def after_fetch(state: ScoutState):
    return "fetch" if len(state.get("postings", [])) < state["search_plan"].target_postings and state.get("search_attempt", 0) < 3 else "analyze"


def analyze(state: ScoutState):
    posts = state.get("postings", [])
    aliases = {"postgres": "postgresql", "js": "javascript", "ts": "typescript"}
    def normalize_skill(skill: str) -> str:
        normalized = re.sub(r"\s+", " ", skill.strip()).casefold()
        return aliases.get(normalized, normalized)

    employers = Counter(p.employer for p in posts if p.employer)
    groups = {}
    for p in posts:
        if p.salary_min is not None and p.salary_max is not None and p.salary_currency and p.salary_period:
            groups.setdefault((p.salary_currency.upper(), p.salary_period), []).append((p.salary_min + p.salary_max) / 2)
    requested = (state["request"].currency or "").upper()
    key = max((k for k in groups if k[0] == requested), key=lambda k: len(groups[k]), default=None) if requested else None
    if key is None and groups: key = max(groups, key=lambda k: len(groups[k]))
    values = sorted(groups.get(key, []))
    def q(n):
        if not values: return None
        pos = (len(values)-1)*n; lo=int(pos); hi=min(lo+1,len(values)-1)
        return round(values[lo]+(values[hi]-values[lo])*(pos-lo), 2)
    disclosed = sum(p.salary_min is not None or p.salary_max is not None for p in posts)
    # Adzuna descriptions can make a single request exceed Groq's starter TPM quota.
    # Send only the fields needed for analysis and cap each description snippet.
    evidence = [{
        "posting_id": f"posting-{i}", "title": p.title, "employer": p.employer, "location": p.location,
        "posted_date": p.posted_date, "salary_min": p.salary_min,
        "salary_max": p.salary_max, "salary_currency": p.salary_currency,
        "salary_period": p.salary_period, "skills": p.skills,
        "description": p.description[:350],
    } for p in posts]
    parser = llm.with_structured_output(Analysis, method="json_schema")
    # Smaller batches also keep individual requests under modest TPM limits.
    batches = [evidence[i:i+20] for i in range(0, len(evidence), 20)] or [[]]
    partials = []
    for index, batch in enumerate(batches, start=1):
        partials.append(parser.invoke(
            "Analyze this batch of deduplicated job postings. Use only evidence; insights need "
            "confidence and posting counts. Explain small samples. Choose a hiring outlook. "
            "Also extract skills explicitly mentioned in each listing's title or description. "
            "Return one posting_skills entry for every supplied posting_id, with that posting's "
            "unique normalized skills only. Do not infer skills that are not present in the text.\n"
            f"Batch {index}/{len(batches)}, records: {len(batch)}. Request: {state['request'].model_dump_json()}\n"
            f"Evidence: {json.dumps(batch, ensure_ascii=False)}"))
    extracted_by_id: dict[str, set[str]] = {}
    for partial in partials:
        for evidence_item in partial.posting_skills:
            extracted_by_id[evidence_item.posting_id] = {
                normalize_skill(skill) for skill in evidence_item.skills if skill.strip()
            }
    posts = [
        posting.model_copy(update={"skills": sorted(extracted_by_id.get(f"posting-{i}", set()))})
        for i, posting in enumerate(posts)
    ]
    skills = Counter()
    for posting in posts:
        # A skill contributes at most once for each posting.
        skills.update(set(posting.skills))

    if len(partials) == 1:
        result = partials[0]
    else:
        result = parser.invoke(
            "Merge these per-batch analyses into one overall market analysis. Combine insights, "
            "remove duplicates, and do not add unsupported findings. The deterministic overall "
            "counts and salary statistics follow and must not be recalculated.\n"
            f"Request: {state['request'].model_dump_json()}\nPartial analyses: "
            f"{json.dumps([x.model_dump(exclude={'posting_skills'}) for x in partials], ensure_ascii=False)}\n"
            f"Overall postings={len(posts)}, employers={employers.most_common(10)}, "
            f"skill counts={skills.most_common(20)}, pay disclosures={disclosed}/{len(posts)}, "
            f"salary group={key}, midpoint quantiles={q(0)}/{q(.25)}/{q(.5)}/{q(.75)}/{q(1)}")
    deterministic_insights = []
    if posts:
        deterministic_insights.append(Insight(
            finding=f"Adzuna returned {len(posts)} unique listings for this search. This is the observed search result count, not a verified count of every relevant vacancy in the market.",
            confidence="high", postings_behind=len(posts)))
        deterministic_insights.append(Insight(
            finding=f"Salary was disclosed in {disclosed} of {len(posts)} listings ({disclosed / len(posts):.0%}).",
            confidence="high", postings_behind=len(posts)))
        if values and key:
            deterministic_insights.append(Insight(
                finding=f"Among {len(values)} listings with comparable {key[0]} per {key[1]} pay, the midpoint median is {key[0]} {q(.5):,.0f}; the middle 50% is {key[0]} {q(.25):,.0f}–{q(.75):,.0f}.",
                confidence="medium" if len(values) < 10 else "high", postings_behind=len(values)))
        else:
            deterministic_insights.append(Insight(
                finding="Comparable salary statistics are unavailable: the listings do not have enough salary values with a confirmed common currency and pay period.",
                confidence="high", postings_behind=disclosed))
        if skills:
            deterministic_insights.append(Insight(
                finding=f"Top normalized skills by postings: {', '.join(f'{name} ({count})' for name, count in skills.most_common(10))}.",
                confidence="medium", postings_behind=len(posts)))
        else:
            deterministic_insights.append(Insight(
                finding="No normalized skill tags were available in the collected listing records, so skills could not be ranked.",
                confidence="high", postings_behind=len(posts)))
    else:
        deterministic_insights.append(Insight(
            finding="No unique listings were returned by the search provider; this does not prove that no vacancies exist in the market.",
            confidence="high", postings_behind=0))
    salary_band = (f"{key[0]} {q(.25):,.0f}–{q(.75):,.0f} per {key[1]}" if values and key
                   else "Unavailable: no comparable salary records with confirmed currency and period")
    result = result.model_copy(update={"demand_count": len(posts), "top_employers": [x for x,_ in employers.most_common(10)],
        "top_skills": [x for x,_ in skills.most_common(15)], "pay_disclosure_share": disclosed/len(posts) if posts else 0,
        "insights": deterministic_insights, "recommended_salary_band": salary_band,
        "salary_currency": key[0] if key else None, "salary_period": key[1] if key else None,
        "salary_min": q(0), "salary_p25": q(.25), "salary_median": q(.5), "salary_p75": q(.75), "salary_max": q(1),
        "recency_summary": f"Posting date available on {sum(bool(p.posted_date) for p in posts)} of {len(posts)} listings."})
    return {"analysis": result, "postings": posts}


def render(state: ScoutState):
    a, count, p = state["analysis"], len(state.get("postings", [])), state["search_plan"]
    summary = " ".join(x.finding for x in a.insights[:2]) or f"Found {count} relevant postings for {state['request'].role} in {state['request'].location}."
    notes = list(state.get("search_notes", []))
    if count < p.target_postings: notes.append(f"Target {p.target_postings}; found {count} after initial search and up to two broadenings.")
    brief = MarketBrief(summary=summary, insights=a.insights,
        recommendations={"suggested_job_title": a.suggested_title, "salary_band": a.recommended_salary_band,
          "currency": a.salary_currency, "period": a.salary_period, "top_skills": a.top_skills,
          "requested_skill_focus": state["request"].desired_skills,
          "salary_statistics": {"min":a.salary_min,"p25":a.salary_p25,"median":a.salary_median,"p75":a.salary_p75,"max":a.salary_max},
          "pay_disclosure_share":a.pay_disclosure_share},
        hiring_outlook={"label":a.hiring_outlook,"reason":a.outlook_reason},
        run_notes={"questions_asked":state.get("questions_asked",[]), "answers_given":state.get("clarification_answers",{}),
          "postings_analyzed":count,"top_employers":a.top_employers,"recency":a.recency_summary,
          "search_plan":p.model_dump(),"search_attempts":state.get("search_attempt",0),"search_notes":notes,
          "assumptions":["Salary quantiles use posting range midpoints in one currency and pay period; no FX conversion.","Search results must be validated as current live postings in production."]})
    md = "# Talent Market Brief\n\n## Summary\n\n"+brief.summary+"\n\n## Insights\n\n"
    md += "\n".join(f"- **{x.confidence.title()} confidence** ({x.postings_behind} postings): {x.finding}" for x in brief.insights)
    md += f"\n\n## Recommendations\n\n- **Title:** {a.suggested_title}\n- **Salary:** {a.recommended_salary_band} ({a.salary_currency or 'unknown currency'}, {a.salary_period or 'unknown period'})\n- **Skills:** {', '.join(a.top_skills)}\n\n## Hiring outlook\n\n**{a.hiring_outlook}.** {a.outlook_reason}\n\n## Run notes\n\n- Postings analyzed: {count}\n- Questions: {json.dumps(state.get('questions_asked', []))}\n- Answers: {json.dumps(state.get('clarification_answers', {}))}\n- Search passes: {state.get('search_attempt', 0)}\n" + "\n".join(f"- {x}" for x in notes)
    return {"brief": brief, "brief_json": brief.model_dump_json(indent=2), "brief_markdown": md}


def build_graph():
    g = StateGraph(ScoutState)
    for name, fn in [("intake",intake),("clarify",clarify),("plan",plan),("fetch",fetch),("analyze",analyze),("render",render)]: g.add_node(name,fn)
    g.add_edge(START,"intake"); g.add_edge("intake","clarify"); g.add_edge("clarify","plan"); g.add_edge("plan","fetch")
    g.add_conditional_edges("fetch",after_fetch,{"fetch":"fetch","analyze":"analyze"})
    g.add_edge("analyze","render"); g.add_edge("render",END)
    return g.compile(checkpointer=MemorySaver())
import json
import os
import re
import urllib.parse
import urllib.request
from collections import Counter

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from .schemas import Analysis, HiringRequest, Insight, MarketBrief, Posting, PostingSkillEvidence, ScoutState, SearchPlan

load_dotenv()
llm = ChatGroq(model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"), temperature=0)


def intake(state: ScoutState):
    req = llm.with_structured_output(HiringRequest, method="json_schema").invoke(
        "Extract role, location and optional hiring details from this request. Default date range "
        "to 90 days and target to 30. Preserve unknowns as null.\n" + state["raw_request"])
    return {"request": req}


def clarify(state: ScoutState):
    req = state["request"]
    questions = []
    # Keep clarification deterministic so the graph can always skip a clear request without
    # relying on the LLM to emit a tool call just to return an empty question list.
    if not req.location:
        questions.insert(0, "Which city or area and country should I search? (location: your answer)")
    if not req.role:
        questions.insert(0, "What job role should I search for? (role: your answer)")
    elif req.role.strip().casefold() in {"engineer", "developer", "programmer", "analyst", "designer"}:
        questions.append(f"What kind of {req.role} do you mean (for example, software, civil, or mechanical)? (role: your answer)")
    broad_places = {"texas", "california", "new york", "florida", "united states", "usa", "canada", "india", "uk", "united kingdom"}
    if req.location and req.location.strip().casefold() in broad_places:
        questions.append(f"Should I search all of {req.location}, or a specific city/area? (location: your answer)")
    if not req.seniority:
        questions.append("What seniority should I target (junior, mid-level, senior, staff, or any)? (seniority: your answer)")
    if not req.work_mode:
        questions.append("What work mode should I target (remote, hybrid, on-site, or any)? (work_mode: your answer)")
    if not req.desired_skills:
        questions.append("Which skills should I prioritize, or should I consider any skills? (desired_skills: comma-separated list or any)")
    questions = questions[:3]
    if not questions:
        return {"clarification_questions": [], "questions_asked": []}
    answers = interrupt({"type": "clarification", "questions": questions,
                         "current_request": req.model_dump()})
    answers = answers if isinstance(answers, dict) else {}
    updates = {k: answers.get(k, v) for k, v in {
        "role": req.role, "location": req.location, "seniority": req.seniority,
        "work_mode": req.work_mode, "currency": req.currency}.items()}
    if "desired_skills" in answers:
        skill_text = str(answers["desired_skills"]).strip()
        updates["desired_skills"] = [] if skill_text.casefold() in {"", "any", "none"} else [
            item.strip() for item in skill_text.split(",") if item.strip()
        ]
    updated = req.model_copy(update=updates)
    if not updated.role or not updated.location:
        raise ValueError("Both role and location are required. Resume with role: ... and location: ...")
    return {"request": updated, "clarification_questions": questions,
            "questions_asked": questions,
            "clarification_answers": {str(k): str(v) for k, v in answers.items()}}


def plan(state: ScoutState):
    if not state["request"].role or not state["request"].location:
        raise ValueError("Role and location must be supplied before planning a search.")
    p = llm.with_structured_output(SearchPlan, method="json_schema").invoke(
        "Create 3 to 5 concise job-title search variants. Do not put location, country, work mode, "
        "currency, date range, or target count in title_variants. Include seniority and desired "
        "skills only when provided. Set location_query to the requested location. Copy the request's "
        "date range and target count.\n" + state["request"].model_dump_json())
    return {"search_plan": p, "search_attempt": 0, "search_notes": [], "postings": []}


def fetch(state: ScoutState):
    p, attempt = state["search_plan"], state.get("search_attempt", 0)
    app_id, app_key = os.getenv("ADZUNA_APP_ID"), os.getenv("ADZUNA_APP_KEY")
    country = os.getenv("ADZUNA_COUNTRY", "us").lower()
    if not app_id or not app_key:
        raise RuntimeError("Set ADZUNA_APP_ID and ADZUNA_APP_KEY in .env before searching.")
    # Broaden progressively across three calls: all variants, core title, then general role terms.
    variants = p.title_variants[:5]
    what = variants[0] if attempt == 0 else (variants[min(attempt, len(variants)-1)] if variants else "")
    params = {"app_id": app_id, "app_key": app_key, "results_per_page": 50,
              "what": what, "where": p.location_query, "max_days_old": p.date_range_days,
              "sort_by": "date", "content-type": "application/json"}
    requested_skills = state["request"].desired_skills
    if requested_skills:
        # Keep the role in `what`; `what_or` asks Adzuna to match any preferred skill keyword.
        params["what_or"] = " ".join(requested_skills)
    elif attempt == 0 and len(variants) > 1:
        params["what_or"] = " ".join(variants[1:])
    if attempt == 2:
        params.pop("max_days_old", None)
    url = f"https://api.adzuna.com/v1/api/jobs/{country}/search/1?{urllib.parse.urlencode(params)}"
    request = urllib.request.Request(url, headers={"Accept": "application/json", "User-Agent": "TalentMarketScout/0.1"})
    with urllib.request.urlopen(request, timeout=30) as response:
        raw = json.loads(response.read().decode("utf-8")).get("results", [])
    found = []
    for row in raw:
        location = row.get("location", {}).get("display_name", p.location_query)
        company = row.get("company", {}).get("display_name", "Unknown employer")
        salary = row.get("salary_min")
        salary_max = row.get("salary_max")
        # Adzuna's public search response provides annualized salary numbers where available.
        found.append(Posting(title=row.get("title", "Untitled"), employer=company, location=location,
            url=row.get("redirect_url") or row.get("adref") or "", description=row.get("description", ""),
            posted_date=row.get("created"), salary_min=salary, salary_max=salary_max,
            salary_currency=None, salary_period="year" if salary is not None or salary_max is not None else None,
            skills=[]))
    # Adzuna API search doesn't consistently expose currency in the listing result; do not guess it.
    if os.getenv("ADZUNA_CURRENCY"):
        found = [x.model_copy(update={"salary_currency": os.getenv("ADZUNA_CURRENCY").upper()}) for x in found]
    urls = {x.url.rstrip("/").casefold() for x in state.get("postings", [])}
    fps = {(x.title.casefold(), x.employer.casefold(), x.location.casefold()) for x in state.get("postings", [])}
    merged = list(state.get("postings", []))
    for x in found:
        fp = (x.title.casefold(), x.employer.casefold(), x.location.casefold())
        if x.url.rstrip("/").casefold() not in urls and fp not in fps:
            merged.append(x); urls.add(x.url.rstrip("/").casefold()); fps.add(fp)
    notes = state.get("search_notes", []) + [f"Pass {attempt + 1}: {len(found)} candidates, {len(merged)} unique."]
    return {"postings": merged, "search_attempt": attempt + 1, "search_notes": notes}


def after_fetch(state: ScoutState):
    return "fetch" if len(state.get("postings", [])) < state["search_plan"].target_postings and state.get("search_attempt", 0) < 3 else "analyze"


def analyze(state: ScoutState):
    posts = state.get("postings", [])
    aliases = {"postgres": "postgresql", "js": "javascript", "ts": "typescript"}
    def normalize_skill(skill: str) -> str:
        normalized = re.sub(r"\s+", " ", skill.strip()).casefold()
        return aliases.get(normalized, normalized)

    employers = Counter(p.employer for p in posts if p.employer)
    groups = {}
    for p in posts:
        if p.salary_min is not None and p.salary_max is not None and p.salary_currency and p.salary_period:
            groups.setdefault((p.salary_currency.upper(), p.salary_period), []).append((p.salary_min + p.salary_max) / 2)
    requested = (state["request"].currency or "").upper()
    key = max((k for k in groups if k[0] == requested), key=lambda k: len(groups[k]), default=None) if requested else None
    if key is None and groups: key = max(groups, key=lambda k: len(groups[k]))
    values = sorted(groups.get(key, []))
    def q(n):
        if not values: return None
        pos = (len(values)-1)*n; lo=int(pos); hi=min(lo+1,len(values)-1)
        return round(values[lo]+(values[hi]-values[lo])*(pos-lo), 2)
    disclosed = sum(p.salary_min is not None or p.salary_max is not None for p in posts)
    # Adzuna descriptions can make a single request exceed Groq's starter TPM quota.
    # Send only the fields needed for analysis and cap each description snippet.
    evidence = [{
    "posting_id": f"posting-{i}",
    "title": p.title,
    "employer": p.employer,
    "location": p.location,
    "posted_date": p.posted_date,
    "salary_min": p.salary_min,
    "salary_max": p.salary_max,
    "salary_currency": p.salary_currency,
    "salary_period": p.salary_period,
    "skills": p.skills,
    "description": p.description[:350],
    } for i, p in enumerate(posts)]
    parser = llm.with_structured_output(Analysis, method="json_schema")
    # Smaller batches also keep individual requests under modest TPM limits.
    batches = [evidence[i:i+20] for i in range(0, len(evidence), 20)] or [[]]
    partials = []
    for index, batch in enumerate(batches, start=1):
        partials.append(parser.invoke(
            "Analyze this batch of deduplicated job postings. Use only evidence; insights need "
            "confidence and posting counts. Explain small samples. Choose a hiring outlook. "
            "Also extract skills explicitly mentioned in each listing's title or description. "
            "Return one posting_skills entry for every supplied posting_id, with that posting's "
            "unique normalized skills only. Do not infer skills that are not present in the text.\n"
            f"Batch {index}/{len(batches)}, records: {len(batch)}. Request: {state['request'].model_dump_json()}\n"
            f"Evidence: {json.dumps(batch, ensure_ascii=False)}"))
    extracted_by_id: dict[str, set[str]] = {}
    for partial in partials:
        for evidence_item in partial.posting_skills:
            extracted_by_id[evidence_item.posting_id] = {
                normalize_skill(skill) for skill in evidence_item.skills if skill.strip()
            }
    posts = [
        posting.model_copy(update={"skills": sorted(extracted_by_id.get(f"posting-{i}", set()))})
        for i, posting in enumerate(posts)
    ]
    skills = Counter()
    for posting in posts:
        # A skill contributes at most once for each posting.
        skills.update(set(posting.skills))

    if len(partials) == 1:
        result = partials[0]
    else:
        result = parser.invoke(
            "Merge these per-batch analyses into one overall market analysis. Combine insights, "
            "remove duplicates, and do not add unsupported findings. The deterministic overall "
            "counts and salary statistics follow and must not be recalculated.\n"
            f"Request: {state['request'].model_dump_json()}\nPartial analyses: "
            f"{json.dumps([x.model_dump(exclude={'posting_skills'}) for x in partials], ensure_ascii=False)}\n"
            f"Overall postings={len(posts)}, employers={employers.most_common(10)}, "
            f"skill counts={skills.most_common(20)}, pay disclosures={disclosed}/{len(posts)}, "
            f"salary group={key}, midpoint quantiles={q(0)}/{q(.25)}/{q(.5)}/{q(.75)}/{q(1)}")
    deterministic_insights = []
    if posts:
        deterministic_insights.append(Insight(
            finding=f"Adzuna returned {len(posts)} unique listings for this search. This is the observed search result count, not a verified count of every relevant vacancy in the market.",
            confidence="high", postings_behind=len(posts)))
        deterministic_insights.append(Insight(
            finding=f"Salary was disclosed in {disclosed} of {len(posts)} listings ({disclosed / len(posts):.0%}).",
            confidence="high", postings_behind=len(posts)))
        if values and key:
            deterministic_insights.append(Insight(
                finding=f"Among {len(values)} listings with comparable {key[0]} per {key[1]} pay, the midpoint median is {key[0]} {q(.5):,.0f}; the middle 50% is {key[0]} {q(.25):,.0f}–{q(.75):,.0f}.",
                confidence="medium" if len(values) < 10 else "high", postings_behind=len(values)))
        else:
            deterministic_insights.append(Insight(
                finding="Comparable salary statistics are unavailable: the listings do not have enough salary values with a confirmed common currency and pay period.",
                confidence="high", postings_behind=disclosed))
        if skills:
            deterministic_insights.append(Insight(
                finding=f"Top normalized skills by postings: {', '.join(f'{name} ({count})' for name, count in skills.most_common(10))}.",
                confidence="medium", postings_behind=len(posts)))
        else:
            deterministic_insights.append(Insight(
                finding="No normalized skill tags were available in the collected listing records, so skills could not be ranked.",
                confidence="high", postings_behind=len(posts)))
    else:
        deterministic_insights.append(Insight(
            finding="No unique listings were returned by the search provider; this does not prove that no vacancies exist in the market.",
            confidence="high", postings_behind=0))
    salary_band = (f"{key[0]} {q(.25):,.0f}–{q(.75):,.0f} per {key[1]}" if values and key
                   else "Unavailable: no comparable salary records with confirmed currency and period")
    result = result.model_copy(update={"demand_count": len(posts), "top_employers": [x for x,_ in employers.most_common(10)],
        "top_skills": [x for x,_ in skills.most_common(15)], "pay_disclosure_share": disclosed/len(posts) if posts else 0,
        "insights": deterministic_insights, "recommended_salary_band": salary_band,
        "salary_currency": key[0] if key else None, "salary_period": key[1] if key else None,
        "salary_min": q(0), "salary_p25": q(.25), "salary_median": q(.5), "salary_p75": q(.75), "salary_max": q(1),
        "recency_summary": f"Posting date available on {sum(bool(p.posted_date) for p in posts)} of {len(posts)} listings."})
    return {"analysis": result, "postings": posts}


def render(state: ScoutState):
    a, count, p = state["analysis"], len(state.get("postings", [])), state["search_plan"]
    summary = " ".join(x.finding for x in a.insights[:2]) or f"Found {count} relevant postings for {state['request'].role} in {state['request'].location}."
    notes = list(state.get("search_notes", []))
    if count < p.target_postings: notes.append(f"Target {p.target_postings}; found {count} after initial search and up to two broadenings.")
    brief = MarketBrief(summary=summary, insights=a.insights,
        recommendations={"suggested_job_title": a.suggested_title, "salary_band": a.recommended_salary_band,
          "currency": a.salary_currency, "period": a.salary_period, "top_skills": a.top_skills,
          "requested_skill_focus": state["request"].desired_skills,
          "salary_statistics": {"min":a.salary_min,"p25":a.salary_p25,"median":a.salary_median,"p75":a.salary_p75,"max":a.salary_max},
          "pay_disclosure_share":a.pay_disclosure_share},
        hiring_outlook={"label":a.hiring_outlook,"reason":a.outlook_reason},
        run_notes={"questions_asked":state.get("questions_asked",[]), "answers_given":state.get("clarification_answers",{}),
          "postings_analyzed":count,"top_employers":a.top_employers,"recency":a.recency_summary,
          "search_plan":p.model_dump(),"search_attempts":state.get("search_attempt",0),"search_notes":notes,
          "assumptions":["Salary quantiles use posting range midpoints in one currency and pay period; no FX conversion.","Search results must be validated as current live postings in production."]})
    md = "# Talent Market Brief\n\n## Summary\n\n"+brief.summary+"\n\n## Insights\n\n"
    md += "\n".join(f"- **{x.confidence.title()} confidence** ({x.postings_behind} postings): {x.finding}" for x in brief.insights)
    md += f"\n\n## Recommendations\n\n- **Title:** {a.suggested_title}\n- **Salary:** {a.recommended_salary_band} ({a.salary_currency or 'unknown currency'}, {a.salary_period or 'unknown period'})\n- **Skills:** {', '.join(a.top_skills)}\n\n## Hiring outlook\n\n**{a.hiring_outlook}.** {a.outlook_reason}\n\n## Run notes\n\n- Postings analyzed: {count}\n- Questions: {json.dumps(state.get('questions_asked', []))}\n- Answers: {json.dumps(state.get('clarification_answers', {}))}\n- Search passes: {state.get('search_attempt', 0)}\n" + "\n".join(f"- {x}" for x in notes)
    return {"brief": brief, "brief_json": brief.model_dump_json(indent=2), "brief_markdown": md}


def build_graph():
    g = StateGraph(ScoutState)
    for name, fn in [("intake",intake),("clarify",clarify),("plan",plan),("fetch",fetch),("analyze",analyze),("render",render)]: g.add_node(name,fn)
    g.add_edge(START,"intake"); g.add_edge("intake","clarify"); g.add_edge("clarify","plan"); g.add_edge("plan","fetch")
    g.add_conditional_edges("fetch",after_fetch,{"fetch":"fetch","analyze":"analyze"})
    g.add_edge("analyze","render"); g.add_edge("render",END)
    return g.compile(checkpointer=MemorySaver())
