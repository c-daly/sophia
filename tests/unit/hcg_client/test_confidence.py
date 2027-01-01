"""Check what an update means, including deliberately missing evidence."""

import math

import pytest

from sophia.hcg_client.confidence import Confidence, REPORTS, prior

pytestmark = pytest.mark.unit


def score(value):
    fields = value.properties()
    assert fields["confidence"] == pytest.approx(
        fields["confidence_alpha"]
        / (fields["confidence_alpha"] + fields["confidence_beta"])
    )
    assert Confidence.read(fields) == value
    return fields["confidence"]


def test_prior_tracks_the_claim_being_made():
    assert prior() == prior(placed_by="root_fallback") == 0.5
    assert prior(source="executor", derivation="imagined") == 0.5
    assert 0.5 < prior(placed_by="parent_resolution") < prior(source="ingestion") < 1
    assert prior(source="executor", estimate=0) == 0
    assert prior(source="executor", estimate=1) == 1
    assert score(Confidence.read({"confidence": 1.0}).report(False)) < 1
    assert score(Confidence.read({"confidence": 0.0}).report(True)) > 0


@pytest.mark.parametrize(
    "invalid", [True, False, "0.4", -0.1, 1.01, math.nan, math.inf, {}, None]
)
def test_malformed_estimate_cannot_become_evidence(invalid):
    assert prior(estimate=invalid) == 0.5
    with pytest.raises(ValueError):
        Confidence().report(True, source="test", rating=invalid)


def test_distinct_sources_and_repetition_have_different_weights():
    first = Confidence().report(True, source="one")
    same = first.report(True, source="one")
    independent = first.report(True, source="two")
    assert score(first) == pytest.approx(0.6)
    assert score(first) < score(same) < score(independent)
    repeated = Confidence()
    for _ in range(1000):
        repeated = repeated.report(True)
    assert score(repeated) < score(independent)
    assert repeated.properties()[REPORTS] is None
    assert score(Confidence().report(False)) == pytest.approx(0.4)
    assert score(first.report(False, source="one")) == 0.5
    assert score(first.report(False, source="two")) == 0.5


def test_reweighting_is_reversible_order_independent_and_local():
    base = Confidence(initial=0.35)
    one = base.report(True, source="one", rating=0.9)
    two = one.report(False, source="two", rating=0.1)
    reverse = base.report(False, source="two", rating=0.1).report(
        True, source="one", rating=0.9
    )
    assert two.properties() == reverse.properties()
    assert score(two.reweight({"one": 0.9})) == score(one)
    assert score(two.reweight({})) == score(base)
    assert score(two.reweight({"one": 0.1, "two": 0.9})) < score(base) < score(two)
    assert two.reweight({}).reweight({"one": 0.9, "two": 0.1}) == two
