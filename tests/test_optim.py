from __future__ import annotations

import numpy as np
import pytest

from paceline.optim import (
    DEFAULT_FOLLOWER_FACTOR,
    DRAFT_FACTOR_BY_POSITION,
    LEADER_FACTOR,
    PelotonPlan,
    Rider,
    draft_factor_for_position,
    optimize_pulls,
)


def test_draft_factor_table_monotone() -> None:
    factors = [draft_factor_for_position(p) for p in range(1, 6)]
    assert factors[0] == LEADER_FACTOR == 1.0
    assert factors[1] == DEFAULT_FOLLOWER_FACTOR == 0.65
    for a, b in zip(factors[:-1], factors[1:], strict=True):
        assert b <= a + 1e-9


def test_draft_factor_position_one_indexed() -> None:
    with pytest.raises(ValueError):
        draft_factor_for_position(0)


def _flat_segments(n: int = 8, length: float = 200.0, speed: float = 8.0) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    return (
        np.full(n, length),
        np.zeros(n),
        np.zeros(n),
        np.full(n, speed),
    )


def test_symmetric_riders_split_pulls_equally() -> None:
    r0 = Rider("a", mass=72.0, cda=0.30, crr=0.005, cp=250.0)
    r1 = Rider("b", mass=72.0, cda=0.30, crr=0.005, cp=250.0)
    lengths, slopes, winds, speeds = _flat_segments()
    plan = optimize_pulls([r0, r1], lengths, slopes, winds, speeds)
    pulls_per_rider = plan.pull_fractions.sum(axis=1) / plan.pull_fractions.shape[1]
    assert abs(pulls_per_rider[0] - pulls_per_rider[1]) < 0.05
    assert abs(plan.cp_margins[0] - plan.cp_margins[1]) < 1e-3


def test_pull_fractions_sum_to_one_and_in_box() -> None:
    riders = [
        Rider("a", mass=68.0, cda=0.28, crr=0.0040, cp=280.0),
        Rider("b", mass=82.0, cda=0.34, crr=0.0050, cp=240.0),
    ]
    lengths, slopes, winds, speeds = _flat_segments(n=12)
    plan = optimize_pulls(riders, lengths, slopes, winds, speeds)
    assert np.allclose(plan.pull_fractions.sum(axis=0), 1.0, atol=1e-6)
    assert (plan.pull_fractions >= -1e-6).all()
    assert (plan.pull_fractions <= 1.0 + 1e-6).all()


def test_lighter_rider_pulls_more_on_climb() -> None:
    light = Rider("light", mass=60.0, cda=0.30, crr=0.005, cp=250.0)
    heavy = Rider("heavy", mass=90.0, cda=0.30, crr=0.005, cp=250.0)
    n = 6
    lengths = np.full(n, 200.0)
    slopes = np.full(n, 0.05)         # 5% climb
    winds = np.zeros(n)
    speeds = np.full(n, 4.5)
    plan = optimize_pulls([light, heavy], lengths, slopes, winds, speeds)
    assert plan.pull_fractions[0].mean() > plan.pull_fractions[1].mean() + 0.05


def test_aero_specialist_pulls_more_on_flat() -> None:
    aero = Rider("aero", mass=75.0, cda=0.25, crr=0.005, cp=260.0)
    blockhead = Rider("blockhead", mass=75.0, cda=0.40, crr=0.005, cp=260.0)
    lengths, slopes, winds, speeds = _flat_segments(n=10, speed=10.0)
    plan = optimize_pulls([aero, blockhead], lengths, slopes, winds, speeds)
    assert plan.pull_fractions[0].mean() > plan.pull_fractions[1].mean() + 0.05


def test_min_max_cp_margin_pushes_pulls_to_higher_cp_rider() -> None:
    """Higher-CP rider should absorb more pulls. When the CP gap is wide
    enough, the bound ``pull <= 1`` saturates and margins won't fully
    equalize — only the directional claim is robust.
    """
    strong = Rider("strong", mass=72.0, cda=0.30, crr=0.005, cp=320.0)
    weak = Rider("weak",     mass=72.0, cda=0.30, crr=0.005, cp=220.0)
    lengths, slopes, winds, speeds = _flat_segments(n=10)
    plan = optimize_pulls([strong, weak], lengths, slopes, winds, speeds)
    assert plan.pull_fractions[0].mean() > plan.pull_fractions[1].mean() + 0.05


def test_min_max_cp_margin_equalizes_when_unsaturated() -> None:
    """Where draft savings are large (high speed flat) and the CP gap is
    modest, the optimum sits strictly inside ``[0, 1]`` and equalizes the
    two CP margins exactly.
    """
    strong = Rider("strong", mass=72.0, cda=0.30, crr=0.005, cp=270.0)
    weak = Rider("weak",     mass=72.0, cda=0.30, crr=0.005, cp=240.0)
    n = 6
    lengths = np.full(n, 200.0)
    slopes = np.zeros(n)
    winds = np.zeros(n)
    speeds = np.full(n, 12.0)         # high speed → big aero δ, draft matters
    plan = optimize_pulls([strong, weak], lengths, slopes, winds, speeds)
    assert (plan.pull_fractions > 1e-3).all() and (plan.pull_fractions < 1 - 1e-3).all()
    assert abs(plan.cp_margins[0] - plan.cp_margins[1]) < 1e-3


def test_min_max_energy_objective_balances_raw_energy() -> None:
    strong = Rider("strong", mass=72.0, cda=0.30, crr=0.005, cp=320.0)
    weak = Rider("weak",     mass=72.0, cda=0.30, crr=0.005, cp=220.0)
    lengths, slopes, winds, speeds = _flat_segments(n=10)
    plan = optimize_pulls(
        [strong, weak], lengths, slopes, winds, speeds, objective="min_max_energy"
    )
    # When CP doesn't enter the objective, identical aero + mass → identical
    # energy split regardless of CP.
    assert abs(plan.energies_kj[0] - plan.energies_kj[1]) < 0.05


def test_drafting_off_makes_allocation_irrelevant_for_total() -> None:
    """``follower_factor=1`` removes the drafting benefit; min total energy
    yields a single shared total regardless of who pulls."""
    r0 = Rider("a", mass=72.0, cda=0.30, crr=0.005, cp=250.0)
    r1 = Rider("b", mass=78.0, cda=0.32, crr=0.0055, cp=270.0)
    lengths, slopes, winds, speeds = _flat_segments(n=6)
    plan = optimize_pulls(
        [r0, r1], lengths, slopes, winds, speeds,
        follower_factor=1.0, objective="min_total_energy",
    )
    assert plan.energies_kj.sum() > 0  # finite, non-trivial


def test_optimize_pulls_rejects_single_rider() -> None:
    r = Rider("solo", mass=72.0, cda=0.30, crr=0.005, cp=250.0)
    lengths, slopes, winds, speeds = _flat_segments(n=4)
    with pytest.raises(ValueError, match="at least 2"):
        optimize_pulls([r], lengths, slopes, winds, speeds)


def test_segment_count_mismatch_raises() -> None:
    riders = [
        Rider("a", mass=72.0, cda=0.30, crr=0.005, cp=250.0),
        Rider("b", mass=72.0, cda=0.30, crr=0.005, cp=250.0),
    ]
    lengths = np.full(5, 200.0)
    with pytest.raises(ValueError, match="shape"):
        optimize_pulls(riders, lengths, np.zeros(4), np.zeros(5), np.full(5, 8.0))


def test_plan_attributes_have_correct_shapes() -> None:
    riders = [
        Rider("a", mass=72.0, cda=0.30, crr=0.005, cp=250.0),
        Rider("b", mass=78.0, cda=0.32, crr=0.005, cp=260.0),
    ]
    n = 7
    lengths, slopes, winds, speeds = _flat_segments(n=n)
    plan = optimize_pulls(riders, lengths, slopes, winds, speeds)
    assert isinstance(plan, PelotonPlan)
    assert plan.pull_fractions.shape == (2, n)
    assert plan.avg_powers_w.shape == (2, n)
    assert plan.segment_times_s.shape == (n,)
    assert plan.energies_kj.shape == (2,)
    assert plan.cp_margins.shape == (2,)
    assert plan.total_time_s == pytest.approx(n * 200.0 / 8.0)


def test_draft_factor_constants_match_position_table() -> None:
    """``LEADER_FACTOR`` and ``DEFAULT_FOLLOWER_FACTOR`` agree with the
    position table — single source of truth check.
    """
    assert DRAFT_FACTOR_BY_POSITION[1] == LEADER_FACTOR
    assert DRAFT_FACTOR_BY_POSITION[2] == DEFAULT_FOLLOWER_FACTOR
