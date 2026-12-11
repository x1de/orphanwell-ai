import uuid
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

from app.actions import Action

CandidateKind = Literal["map", "lidar", "known_orphan"]
Outcome = Literal["confirmed", "leaking", "no_well", "inaccessible"]


class Point(BaseModel):
    type: Literal["Point"] = "Point"
    coordinates: tuple[float, float]  # [lon, lat], EPSG:4326


class CandidateProperties(BaseModel):
    cand_id: str
    kind: CandidateKind
    probability: float
    risk_score: float
    rank: int
    reasons: list[str]
    dist_water_well_m: float | None
    dist_building_m: float | None
    dist_stream_m: float | None
    danger: float | None = Field(description="0-1: what a leak here would reach (ADR 0008)")
    in_mined_area: bool
    action: Action | None
    action_label: str | None
    expected_cost_usd: float | None = Field(
        description="Check cost plus P(well) x plugging cost (ADR 0009)"
    )


class CandidateFeature(BaseModel):
    type: Literal["Feature"] = "Feature"
    id: str
    geometry: Point
    properties: CandidateProperties


class CandidateCollection(BaseModel):
    type: Literal["FeatureCollection"] = "FeatureCollection"
    run_id: uuid.UUID | None
    features: list[CandidateFeature]


class CandidateDetail(CandidateFeature):
    map_crop_url: str
    lidar_chip_url: str
    triage: "TriageOut | None" = None


class FeedbackIn(BaseModel):
    cand_id: str
    outcome: Outcome
    lon: float | None = Field(default=None, ge=-180, le=180, description="Where the user stood")
    lat: float | None = Field(default=None, ge=-90, le=90)
    note: str | None = None


class FeedbackOut(BaseModel):
    feedback_id: uuid.UUID
    created_at: datetime
    refit_queued: bool


class Plan(BaseModel):
    budget_usd: float
    spent_usd: float = Field(description="Expected spend: checks plus P(well) x plugging")
    expected_wells: float = Field(description="Expected number of real wells among the sites")
    risk_covered: float = Field(description="Sum of risk scores of the chosen sites")
    risk_covered_by_rank: float = Field(
        description="Risk covered by the same budget spent straight down the risk ranking"
    )
    risk_total: float = Field(description="Sum of risk scores of every site that needs action")
    sites: list[CandidateFeature] = Field(description="Chosen sites, in funding order")


class RankMove(BaseModel):
    cand_id: str
    old_rank: int
    new_rank: int
    old_probability: float
    new_probability: float
    why: str


class RunSummary(BaseModel):
    run_id: uuid.UUID
    kind: str
    started_at: datetime
    summary: str | None = Field(description="Plain-English account of what changed")
    moves: list[RankMove] = Field(description="Sites that moved most in rank")


class WorkOrder(BaseModel):
    access: str
    bring: list[str]
    check: list[str]
    safety: str


class TriageIn(BaseModel):
    cand_id: str
    verdict: Literal["keep", "demote"]
    lookalike: str
    confidence: Literal["low", "medium", "high"]
    reason: str
    work_order: WorkOrder
    model: str


class TriageOut(TriageIn):
    created_at: datetime


class RouteStop(BaseModel):
    order: int
    leg_km: float = Field(description="Straight-line km from the previous stop")
    site: CandidateFeature
    work_order: WorkOrder | None


class Route(BaseModel):
    total_km: float = Field(description="Straight-line km; roads add roughly a third")
    stops: list[RouteStop]


CandidateDetail.model_rebuild()
