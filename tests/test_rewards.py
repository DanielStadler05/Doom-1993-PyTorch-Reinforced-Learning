"""Unit tests for the custom reward shapers (pure Python, no ViZDoom needed)."""

import pytest

from doom_rl.rewards import (
    DeadlyCorridorShaper,
    DefendTheCenterShaper,
    HealthGatheringShaper,
    NativeRewardShaper,
    health_loss,
    make_reward_shaper,
    shots_fired,
)


def base_vars(**overrides):
    v = {
        "HEALTH": 100.0,
        "SELECTED_WEAPON_AMMO": 26.0,
        "AMMO2": 26.0,
        "KILLCOUNT": 0.0,
        "HITCOUNT": 0.0,
        "DAMAGECOUNT": 0.0,
        "DAMAGE_TAKEN": 0.0,
        "DEAD": 0.0,
        "POSITION_X": 0.0,
        "POSITION_Y": 0.0,
        "POSITION_Z": 0.0,
        "ANGLE": 0.0,
        "ARMOR": 0.0,
    }
    v.update(overrides)
    return v


def test_defend_kill_damage_ammo():
    shaper = DefendTheCenterShaper()
    prev = base_vars()
    curr = base_vars(KILLCOUNT=1.0, HITCOUNT=1.0, DAMAGECOUNT=15.0, SELECTED_WEAPON_AMMO=25.0, AMMO2=25.0)
    r, comps = shaper.compute(prev, curr, native_reward=1.0, terminated=False, truncated=False)
    assert comps["kill"] == pytest.approx(1.0)
    assert comps["damage_dealt"] == pytest.approx(0.30)
    assert comps["ammo"] == pytest.approx(-0.005)
    assert comps["health_loss"] == pytest.approx(0.0)
    assert comps["death"] == pytest.approx(0.0)
    assert r == pytest.approx(1.295)


def test_defend_no_penalty_when_weapon_ammo_uninitialised():
    shaper = DefendTheCenterShaper()
    prev = base_vars(SELECTED_WEAPON_AMMO=-1.0)
    curr = base_vars(SELECTED_WEAPON_AMMO=26.0)
    # Going from -1 (not yet raised) to 26 is not a negative number of shots.
    assert shots_fired(prev, curr) == 0.0
    r, comps = shaper.compute(prev, curr, 0.0, terminated=False, truncated=False)
    assert r == pytest.approx(0.0)
    assert comps["ammo"] == pytest.approx(0.0)


def test_defend_health_loss_and_death_are_capped():
    shaper = DefendTheCenterShaper()
    prev = base_vars(HEALTH=8.0, SELECTED_WEAPON_AMMO=10.0)
    curr = base_vars(HEALTH=-26.0, DEAD=1.0, SELECTED_WEAPON_AMMO=10.0)
    # Only 8 HP were actually left, overkill damage must not be penalised.
    assert health_loss(curr, prev) == pytest.approx(8.0)
    r, comps = shaper.compute(prev, curr, -1.0, terminated=True, truncated=False)
    assert comps["health_loss"] == pytest.approx(-0.08)
    assert comps["death"] == pytest.approx(-2.0)
    assert r == pytest.approx(-2.08)


def test_defend_custom_weights_override_defaults():
    shaper = DefendTheCenterShaper({"kill": 3.0, "death": 10.0})
    assert shaper.weights["kill"] == 3.0
    assert shaper.weights["death"] == 10.0
    assert shaper.weights["ammo"] == 0.005  # default retained
    prev = base_vars()
    curr = base_vars(KILLCOUNT=2.0, DAMAGECOUNT=30.0, SELECTED_WEAPON_AMMO=24.0)
    r, comps = shaper.compute(prev, curr, 0.0, terminated=False, truncated=False)
    assert comps["kill"] == pytest.approx(6.0)


def test_unknown_weight_is_rejected():
    with pytest.raises(ValueError, match="Unknown reward weight"):
        DefendTheCenterShaper({"kills": 2.0})  # typo: should be "kill"
    with pytest.raises(ValueError):
        make_reward_shaper("defend_the_center", {"mode": "shaped", "weights": {"bogus": 1.0}})


def test_deadly_corridor_progress_is_signed_and_telescopes():
    shaper = DeadlyCorridorShaper()
    a = base_vars(POSITION_X=100.0)
    b = base_vars(POSITION_X=140.0)
    c = base_vars(POSITION_X=100.0)
    r_fwd, comps_fwd = shaper.compute(a, b, 40.0, terminated=False, truncated=False)
    r_back, comps_back = shaper.compute(b, c, -40.0, terminated=False, truncated=False)
    assert comps_fwd["progress"] == pytest.approx(4.0)
    assert comps_back["progress"] == pytest.approx(-4.0)
    # A round trip returns exactly to the starting reward baseline (zero net progress reward).
    assert r_fwd + r_back == pytest.approx(0.0, abs=1e-12)


def test_deadly_corridor_combat_components():
    shaper = DeadlyCorridorShaper()
    prev = base_vars(POSITION_X=50.0, SELECTED_WEAPON_AMMO=52.0, HEALTH=100.0)
    curr = base_vars(
        POSITION_X=70.0,
        SELECTED_WEAPON_AMMO=51.0,
        KILLCOUNT=1.0,
        HITCOUNT=1.0,
        DAMAGECOUNT=10.0,
        HEALTH=90.0,
        DAMAGE_TAKEN=10.0,
    )
    r, comps = shaper.compute(prev, curr, 20.0, terminated=False, truncated=False)
    assert comps["progress"] == pytest.approx(2.0)
    assert comps["kill"] == pytest.approx(2.0)
    assert comps["damage_dealt"] == pytest.approx(0.2)
    assert comps["ammo"] == pytest.approx(-0.01)
    assert comps["health_loss"] == pytest.approx(-0.3)
    assert r == pytest.approx(3.89)


def test_deadly_corridor_death_penalty():
    shaper = DeadlyCorridorShaper()
    prev = base_vars(HEALTH=20.0, POSITION_X=400.0)
    curr = base_vars(HEALTH=-14.0, DEAD=1.0, POSITION_X=400.0)
    r, comps = shaper.compute(prev, curr, -100.0, terminated=True, truncated=False)
    assert comps["death"] == pytest.approx(-15.0)
    assert comps["health_loss"] == pytest.approx(-0.6)
    assert r == pytest.approx(-15.6)


def test_health_gathering_components():
    shaper = HealthGatheringShaper()
    prev = base_vars(HEALTH=40.0)
    curr = base_vars(HEALTH=50.0)
    r, comps = shaper.compute(prev, curr, 4.0, terminated=False, truncated=False)
    assert comps["alive"] == pytest.approx(0.02)
    assert comps["health_gain"] == pytest.approx(0.2)
    assert r == pytest.approx(0.22)

    prev = base_vars(HEALTH=10.0)
    curr = base_vars(HEALTH=-2.0, DEAD=1.0)
    r, comps = shaper.compute(prev, curr, -100.0, terminated=True, truncated=False)
    assert comps["death"] == pytest.approx(-5.0)
    assert comps["alive"] == pytest.approx(0.0)
    assert comps["health_loss"] == pytest.approx(-0.2)


def test_native_shaper_passes_reward_through():
    shaper = make_reward_shaper("defend_the_center", {"mode": "native"})
    assert isinstance(shaper, NativeRewardShaper)
    r, comps = shaper.compute(base_vars(), base_vars(KILLCOUNT=1.0), 1.0, terminated=False, truncated=False)
    assert r == 1.0
    assert comps == {"native": 1.0}
    with pytest.raises(ValueError):
        make_reward_shaper("defend_the_center", {"mode": "native", "weights": {"kill": 1.0}})


def test_factory_modes():
    assert isinstance(make_reward_shaper("deadly_corridor", {"mode": "shaped"}), DeadlyCorridorShaper)
    with pytest.raises(ValueError):
        make_reward_shaper("defend_the_center", {"mode": "magic"})
    with pytest.raises(ValueError):
        make_reward_shaper("unknown_scenario", {"mode": "shaped"})
