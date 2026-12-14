from typing import Literal, TypedDict
from pydantic import BaseModel, Field, model_validator


class HiringRequest(BaseModel):
    role: str | None = None
    location: str | None = None
    seniority: str | None = None
    work_mode: Literal["remote", "hybrid", "on-site"] | None = None
    desired_skills: list[str] = Field(default_factory=list)
    currency: str | None = None
    date_range_days: int = 90
    target_postings: int = 30

    @model_validator(mode="before")
    @classmethod
    def unwrap_groq_json_schema_payload(cls, value):
        if isinstance(value, dict) and isinstance(value.get("properties"), dict):
            properties = value["properties"]
            if "role" in properties or "location" in properties:
                return properties
        return value


class Clarification(BaseModel):
    questions: list[str] = Field(default_factory=list, max_length=3)
    resolved_role: str | None = None
    resolved_location: str | None = None


class Posting(BaseModel):
    title: str
    employer: str
    location: str
    url: str
    description: str = ""
    posted_date: str | None = None
    salary_min: float | None = None
    salary_max: float | None = None
    salary_currency: str | None = None
    salary_period: Literal["hour", "month", "year"] | None = None
    skills: list[str] = Field(default_factory=list)


class SearchPlan(BaseModel):
    title_variants: list[str]
    location_query: str
    date_range_days: int
    target_postings: int


class Insight(BaseModel):
    finding: str
    confidence: Literal["high", "medium", "low"]
    postings_behind: int

class PostingSkillEvidence(BaseModel):
    posting_id: str
    skills: list[str] = Field(default_factory=list)

class Analysis(BaseModel):
    demand_count: int
    recency_summary: str
    top_employers: list[str]
    salary_currency: str | None = None
    salary_period: Literal["hour", "month", "year"] | None = None
    salary_min: float | None = None
    salary_p25: float | None = None
    salary_median: float | None = None
    salary_p75: float | None = None
    salary_max: float | None = None
    pay_disclosure_share: float
    top_skills: list[str]
    posting_skills: list[PostingSkillEvidence] = Field(default_factory=list)
    insights: list[Insight]
    suggested_title: str
    recommended_salary_band: str
    hiring_outlook: Literal["Favourable", "Competitive", "Hard to fill"]
    outlook_reason: str


class MarketBrief(BaseModel):
    summary: str
    insights: list[Insight]
    recommendations: dict[str, object]
    hiring_outlook: dict[str, str]
    run_notes: dict[str, object]


class ScoutState(TypedDict, total=False):
    raw_request: str
    request: HiringRequest
    clarification_questions: list[str]
    questions_asked: list[str]
    clarification_answers: dict[str, str]
    search_plan: SearchPlan
    postings: list[Posting]
    search_attempt: int
    search_notes: list[str]
    analysis: Analysis
    brief: MarketBrief
    brief_json: str
    brief_markdown: str