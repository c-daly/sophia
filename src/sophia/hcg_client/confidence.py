"""Finite evidence for one HCG claim, including a reified relationship.

One uncommitted claim starts with one pseudo-observation on either side.
An authored probability has the same finite weight, even at an endpoint.
Unattributed reports share at most one observation of weight. Explicitly
identified sources each contribute a bounded amount based on reliability.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import Any


REPORTS = "__sophia_confidence_reports"
SOURCE_TAG = "source_reliability"
QUALIFIERS = frozenset(
    {
        "polarity",
        "negation",
        "negated",
        "negative",
        "certainty",
        "valid_from",
        "valid_until",
        "valid_to",
        "qualifiers",
        "modality",
        "temporal_scope",
    }
)
FIELDS = frozenset(
    {
        "confidence",
        "confidence_prior",
        "confidence_alpha",
        "confidence_beta",
        "confidence_unattributed_for",
        "confidence_unattributed_against",
        REPORTS,
        "__sophia_confidence_lock",
    }
)


def probability(value: object) -> float | None:
    """Accept finite numeric probabilities, including a deliberate zero."""
    if (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and 0 <= value <= 1
    ):
        return float(value)
    return None


def prior(
    *,
    source: str = "unknown",
    derivation: str = "observed",
    placed_by: object = None,
    estimate: object = None,
) -> float:
    """The initial estimate concerns only the record being created."""
    supplied = probability(estimate)
    if supplied is not None:
        return supplied
    if derivation == "observed" and source in ("executor", "ingestion"):
        # Directly registered activity or a received media sample.
        return 2 / 3
    if source == "emergence" or placed_by in ("parent_resolution", "name_reuse"):
        # Inferred structure gets less support than a direct observation.
        return 0.6
    # Parking at a realm root, imagining a state and merely mentioning an
    # entity all leave the corresponding factual claim open.
    return 0.5


@dataclass(frozen=True)
class Confidence:
    """One finite prior and counts of reports grouped by their common source.

    The empty key groups anonymous reports. The last element of each tuple
    is the reliability used to materialize the current score.
    """

    initial: float = 0.5
    reports: dict[str, tuple[int, int, float]] = field(default_factory=dict)

    @classmethod
    def read(cls, properties: Mapping[str, Any]) -> Confidence:
        """Import a scalar once. The materialized score is never new evidence."""
        initial = prior(
            estimate=properties.get("confidence_prior", properties.get("confidence")),
            source=properties.get("source", "unknown"),
            derivation=properties.get("derivation", "observed"),
            placed_by=properties.get("placed_by"),
        )
        reports: dict[str, tuple[int, int, float]] = {}
        yes = properties.get("confidence_unattributed_for", 0)
        no = properties.get("confidence_unattributed_against", 0)
        if any(type(v) is not int or v < 0 for v in (yes, no)):
            raise ValueError("Invalid HCG confidence counts")
        if yes or no:
            reports[""] = (yes, no, 0.5)
        for source, (yes, no, rating) in json.loads(
            properties.get(REPORTS) or "{}"
        ).items():
            if (
                not source
                or any(type(v) is not int or v < 0 for v in (yes, no))
                or probability(rating) is None
            ):
                raise ValueError("Invalid HCG confidence report")
            reports[source] = (yes, no, rating)
        return cls(initial, reports)

    def report(
        self, supports: bool, *, source: str = "", rating: float = 0.5
    ) -> Confidence:
        """A source earns at most twice its first report's weight."""
        if (
            type(supports) is not bool
            or probability(rating) is None
            or (not source and rating != 0.5)
        ):
            raise ValueError("Invalid HCG report")
        yes, no, _ = self.reports.get(source, (0, 0, rating))
        counts = (yes + int(supports), no + int(not supports), rating)
        return replace(self, reports={**self.reports, source: counts})

    def reweight(self, ratings: Mapping[str, float]) -> Confidence:
        """Reassess directly attributed evidence without creating a report.

        A withdrawn attribution carries no weight. Pooling it as anonymous
        would create a false new source alongside other anonymous reports.
        """
        return replace(
            self,
            reports={
                key: (yes, no, ratings.get(key, 0.0) if key else rating)
                for key, (yes, no, rating) in self.reports.items()
            },
        )

    def properties(self) -> dict[str, Any]:
        """Materialize the weighted Beta counts and their posterior mean."""
        alpha, beta = 2 * self.initial, 2 * (1 - self.initial)
        for source in sorted(self.reports):
            yes, no, rating = self.reports[source]
            weight = 2 * rating / (1 + yes + no)
            alpha += weight * yes
            beta += weight * no
        attributed = dict(self.reports)
        yes, no, _ = attributed.pop("", (0, 0, 0.5))
        return {
            "confidence": alpha / (alpha + beta),
            "confidence_prior": self.initial,
            "confidence_alpha": alpha,
            "confidence_beta": beta,
            "confidence_unattributed_for": yes,
            "confidence_unattributed_against": no,
            REPORTS: (
                json.dumps(attributed, separators=(",", ":"), sort_keys=True)
                if attributed
                else None
            ),
        }
