from fca.contracts import Policy
from fca.decide.policy import LayaAnswer, PolicyStore, arbitrate, more_conservative


def test_more_conservative():
    assert more_conservative("rush") == "normal"
    assert more_conservative("defensive") == "defensive"
    assert more_conservative("bogus") == "cautious"


def test_high_confidence_adopts():
    a = LayaAnswer("advance_right", 0.90, 0.80, "rush", 0.60, 0.50)
    p = arbitrate(a, Policy(target="advance_left", risk="cautious"))
    assert p.target == "advance_right"
    assert p.risk == "rush"
    assert p.source == "laya"
    assert not p.needs_review


def test_mid_confidence_forces_conservative():
    a = LayaAnswer("advance_right", 0.40, 0.35, "normal", 0.60, 0.50)
    p = arbitrate(a, Policy(risk="rush"))
    assert p.target == "advance_right"
    assert p.risk == "cautious"
    assert p.needs_review


def test_low_calibrated_confidence_holds_previous():
    a = LayaAnswer("retreat", 0.50, 0.05, "defensive", 0.80, 0.70)
    prev = Policy(target="advance_left", risk="cautious")
    p = arbitrate(a, prev)
    assert p.target == "advance_left"
    assert p.risk == "cautious"
    assert p.source == "rules"
    assert p.needs_review


def test_low_risk_confidence_keeps_previous_risk():
    a = LayaAnswer("advance_right", 0.90, 0.80, "defensive", 0.20, 0.05)
    p = arbitrate(a, Policy(risk="normal"))
    assert p.target == "advance_right"
    assert p.risk == "normal"


def test_store_returns_copy():
    s = PolicyStore()
    p = s.get()
    p.target = "retreat"
    assert s.get().target == "advance_right"
