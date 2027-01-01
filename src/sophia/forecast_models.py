"""Public forecast inspection types, importable without the cognitive runtime."""

from typing import Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field


class ForecastReview(BaseModel):
    """Public diagnostics omit the underlying facts, identifiers and teacher labels."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    sequence: int = Field(gt=0)
    occurred_at: AwareDatetime
    kind: Literal["action", "adoption"]
    source: Literal["recorded", "replayed", "none"]
    status: Literal[
        "correct",
        "wrong",
        "abstained",
        "unresolved",
        "without_shadow",
        "history_mismatch",
        "oracle",
    ]
    critic_positive: bool
    prediction: bool | None = None
    probability: float | None = Field(default=None, ge=0, le=1)
    support: int | None = Field(default=None, ge=0)
    actual: bool | None = None
    actor_positive: bool | None = None
    same_signal_positive: bool | None = None
    context_positive: bool | None = None


MAX_REVIEWS = 5000


class ForecastReport(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    life_id: str = Field(min_length=1)
    high_watermark: int = Field(ge=0)
    pending_rows: int = Field(ge=0)
    reviews: list[ForecastReview] = Field(max_length=MAX_REVIEWS)
