"""Estimate a proposition from earlier signals in the same context."""

from __future__ import annotations

from collections.abc import Hashable, Iterable
from math import isclose

from pydantic import BaseModel, ConfigDict, Field


class Forecast(BaseModel):
    """Counts permit paired comparisons with and without the current signal."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    resolved: int = Field(ge=0)
    positive: int = Field(ge=0)
    support: int = Field(ge=0)
    hits: int = Field(ge=0)
    probability: float | None = Field(ge=0, le=1)

    @property
    def prediction(self) -> bool | None:
        if self.probability is None or isclose(self.probability, 0.5):
            return None
        return self.probability > 0.5


def forecast(
    signal: Hashable, history: Iterable[tuple[Hashable, bool | None]]
) -> Forecast:
    """Read one source and context, oldest first, with no supplied trust score.

    Predict the outcome conditional on this signal. An adverse signal can
    precede a positive outcome and vice versa. A resolved match k places
    back among matches has weight 1/k. Add one observation on each side
    for smoothing. Missing outcomes supply neither credit nor elapsed trials.
    """
    resolved = positive = 0
    matches = []
    for prior, outcome in history:
        if outcome is None:
            continue
        resolved += 1
        positive += outcome
        if prior == signal:
            matches.append(outcome)

    yes, no = 1.0, 1.0
    for age, outcome in enumerate(reversed(matches), 1):
        if outcome:
            yes += 1 / age
        else:
            no += 1 / age
    return Forecast(
        resolved=resolved,
        positive=positive,
        support=len(matches),
        hits=sum(matches),
        probability=yes / (yes + no) if matches else None,
    )
