"""Reward functions for the ViZDoom scenarios.

ViZDoom exposes engine counters (kills, hits, damage, health, ammo, position)
as *game variables*.  A reward shaper reads those counters before and after
each action and turns the difference into a dense, custom reward signal.

Every shaped reward is a linear combination of interpretable components:

    r_t = sum_k weight_k * phi_k(prev_vars, curr_vars, dead)

The components returned alongside the scalar reward are logged with every
episode, which makes it possible to audit what the agent is actually
optimising.
"""

from __future__ import annotations

from typing import Any, Mapping

# Game variables registered in every ViZDoomEnv and read after every step.
TRACKED_VARIABLES: tuple[str, ...] = (
    "HEALTH",
    "SELECTED_WEAPON_AMMO",
    "AMMO2",
    "KILLCOUNT",
    "HITCOUNT",
    "DAMAGECOUNT",
    "DAMAGE_TAKEN",
    "DEAD",
    "POSITION_X",
    "POSITION_Y",
    "POSITION_Z",
    "ANGLE",
    "ARMOR",
    "SELECTED_WEAPON",
    "ATTACK_READY",
)


# --------------------------------------------------------------------------- #
# Counter helpers (shared by the shapers and the environment's episode stats)
# --------------------------------------------------------------------------- #
def delta_vars(curr: Mapping[str, float], prev: Mapping[str, float], key: str) -> float:
    """Signed change of a game variable between two consecutive states."""
    return float(curr.get(key, 0.0)) - float(prev.get(key, 0.0))


def shots_fired(prev: Mapping[str, float], curr: Mapping[str, float]) -> float:
    """Number of rounds fired between two states.

    ``SELECTED_WEAPON_AMMO`` is -1 before the weapon is raised, so decreases
    while it is negative are ignored.  If a weapon switch increases the ammo
    counter the result is clamped to zero (never a negative number of shots).
    """
    prev_ammo = float(prev.get("SELECTED_WEAPON_AMMO", -1.0))
    curr_ammo = float(curr.get("SELECTED_WEAPON_AMMO", -1.0))
    if prev_ammo < 0.0 or curr_ammo < 0.0:
        return 0.0
    return max(0.0, prev_ammo - curr_ammo)


def health_loss(curr: Mapping[str, float], prev: Mapping[str, float]) -> float:
    """Health points lost between two states, capped to the normal 0..100 pool.

    The cap prevents overkill damage on the killing blow (final health can be
    negative, e.g. -26) from being penalised more than a full health bar.
    """
    prev_h = float(prev.get("HEALTH", 100.0))
    curr_h = float(curr.get("HEALTH", 100.0))
    return max(0.0, min(prev_h, 100.0) - max(curr_h, 0.0))


def health_gain(curr: Mapping[str, float], prev: Mapping[str, float]) -> float:
    """Health points gained between two states (e.g. from a medikit)."""
    prev_h = float(prev.get("HEALTH", 100.0))
    curr_h = float(curr.get("HEALTH", 100.0))
    return max(0.0, min(curr_h, 100.0) - max(prev_h, 0.0))


def is_dead(v: Mapping[str, float]) -> bool:
    """True if the player is dead according to DEAD or a non-positive health."""
    return float(v.get("DEAD", 0.0)) > 0.5 or float(v.get("HEALTH", 100.0)) <= 0.0


# --------------------------------------------------------------------------- #
# Shapers
# --------------------------------------------------------------------------- #
class RewardShaper:
    """Base class for transition-based reward functions."""

    name: str = "base"
    ALLOWED_WEIGHTS: frozenset[str] = frozenset()
    DEFAULT_WEIGHTS: dict[str, float] = {}

    def __init__(self, weights: Mapping[str, float] | None = None) -> None:
        weights = dict(weights or {})
        unknown = set(weights) - set(self.ALLOWED_WEIGHTS)
        if unknown:
            raise ValueError(
                f"Unknown reward weight(s) for '{self.name}': {sorted(unknown)}. "
                f"Allowed: {sorted(self.ALLOWED_WEIGHTS)}"
            )
        merged = dict(self.DEFAULT_WEIGHTS)
        for key, value in weights.items():
            merged[key] = float(value)
        self.weights: dict[str, float] = merged

    def reset(self) -> None:
        """Reset any per-episode state (shapers here are stateless)."""

    def compute(
        self,
        prev_vars: Mapping[str, float],
        curr_vars: Mapping[str, float],
        native_reward: float,
        *,
        terminated: bool,
        truncated: bool,
    ) -> tuple[float, dict[str, float]]:
        """Return ``(reward, components)`` for one environment transition."""
        raise NotImplementedError


class NativeRewardShaper(RewardShaper):
    """Pass through the reward computed by ViZDoom itself (baseline)."""

    name = "native"

    def __init__(self, weights: Mapping[str, float] | None = None) -> None:
        if weights:
            raise ValueError(
                "reward.weights is not used when reward.mode='native'. "
                "Remove the weights or switch to mode='shaped'."
            )
        self.weights = {}

    def compute(self, prev_vars, curr_vars, native_reward, *, terminated, truncated):
        value = float(native_reward)
        return value, {"native": value}


class DefendTheCenterShaper(RewardShaper):
    """Shaped reward for ``defend_the_center``.

    Components (per transition):
      kill          +kill * max(0, dKILLCOUNT)      sparse task reward
      damage_dealt  +damage_dealt * max(0, dDAMAGECOUNT)  dense credit for hurting enemies
      ammo          -ammo * shots_fired             small cost per bullet (26 rounds total!)
      health_loss   -health_loss * HP_lost          penalises letting monsters hurt the agent
      death         -death on death                 extra terminal penalty
      alive         +alive while alive              optional small survival bonus (default 0)
    """

    name = "defend_the_center"
    ALLOWED_WEIGHTS = frozenset({"kill", "damage_dealt", "ammo", "health_loss", "death", "alive"})
    DEFAULT_WEIGHTS = {
        "kill": 1.0,
        "damage_dealt": 0.02,
        "ammo": 0.005,
        "health_loss": 0.01,
        "death": 2.0,
        "alive": 0.0,
    }

    def compute(self, prev_vars, curr_vars, native_reward, *, terminated, truncated):
        w = self.weights
        kills = max(0.0, delta_vars(curr_vars, prev_vars, "KILLCOUNT"))
        damage = max(0.0, delta_vars(curr_vars, prev_vars, "DAMAGECOUNT"))
        shots = shots_fired(prev_vars, curr_vars)
        lost = health_loss(curr_vars, prev_vars)
        dead = is_dead(curr_vars)

        components = {
            "kill": w["kill"] * kills,
            "damage_dealt": w["damage_dealt"] * damage,
            "ammo": -w["ammo"] * shots,
            "health_loss": -w["health_loss"] * lost,
            "death": -w["death"] if dead else 0.0,
            "alive": w["alive"] if not dead else 0.0,
        }
        return float(sum(components.values())), components


class DeadlyCorridorShaper(RewardShaper):
    """Shaped reward for ``deadly_corridor`` (navigation + combat + survival).

    Components (per transition):
      progress      +progress * (x_t - x_{t-1})     signed progress along the corridor
      kill          +kill * max(0, dKILLCOUNT)      reward for eliminating monsters
      damage_dealt  +damage_dealt * max(0, dDAMAGECOUNT)  dense credit for hitting shots
      ammo          -ammo * shots_fired             small cost per round fired
      health_loss   -health_loss * HP_lost          penalises taking damage
      death         -death on death                 terminal penalty (with default -15)
      step          -step per decision step         optional time pressure (default 0)
      alive         +alive while alive              optional survival bonus (default 0)

    The signed position delta is a telescoping potential: walking backwards
    gives back exactly what walking forwards earned, so there is no reward for
    oscillating in place.
    """

    name = "deadly_corridor"
    ALLOWED_WEIGHTS = frozenset(
        {"progress", "kill", "damage_dealt", "ammo", "health_loss", "death", "step", "alive"}
    )
    DEFAULT_WEIGHTS = {
        "progress": 0.1,
        "kill": 2.0,
        "damage_dealt": 0.02,
        "ammo": 0.01,
        "health_loss": 0.03,
        "death": 15.0,
        "step": 0.0,
        "alive": 0.0,
    }

    def compute(self, prev_vars, curr_vars, native_reward, *, terminated, truncated):
        w = self.weights
        progress = delta_vars(curr_vars, prev_vars, "POSITION_X")
        kills = max(0.0, delta_vars(curr_vars, prev_vars, "KILLCOUNT"))
        damage = max(0.0, delta_vars(curr_vars, prev_vars, "DAMAGECOUNT"))
        shots = shots_fired(prev_vars, curr_vars)
        lost = health_loss(curr_vars, prev_vars)
        dead = is_dead(curr_vars)

        components = {
            "progress": w["progress"] * progress,
            "kill": w["kill"] * kills,
            "damage_dealt": w["damage_dealt"] * damage,
            "ammo": -w["ammo"] * shots,
            "health_loss": -w["health_loss"] * lost,
            "death": -w["death"] if dead else 0.0,
            "step": -w["step"],
            "alive": w["alive"] if not dead else 0.0,
        }
        return float(sum(components.values())), components


class HealthGatheringShaper(RewardShaper):
    """Shaped reward for ``health_gathering`` (survive on acid, collect medikits).

    Components (per transition):
      alive         +alive while alive              keeps the agent moving/staying alive
      health_gain   +health_gain * HP_gained        reward for picking up medikits
      health_loss   -health_loss * HP_lost          penalises acid damage
      death         -death on death                 terminal penalty
    """

    name = "health_gathering"
    ALLOWED_WEIGHTS = frozenset({"alive", "health_gain", "health_loss", "death"})
    DEFAULT_WEIGHTS = {
        "alive": 0.02,
        "health_gain": 0.02,
        "health_loss": 0.02,
        "death": 5.0,
    }

    def compute(self, prev_vars, curr_vars, native_reward, *, terminated, truncated):
        w = self.weights
        gained = health_gain(curr_vars, prev_vars)
        lost = health_loss(curr_vars, prev_vars)
        dead = is_dead(curr_vars)

        components = {
            "alive": w["alive"] if not dead else 0.0,
            "health_gain": w["health_gain"] * gained,
            "health_loss": -w["health_loss"] * lost,
            "death": -w["death"] if dead else 0.0,
        }
        return float(sum(components.values())), components


SHAPER_REGISTRY: dict[str, type[RewardShaper]] = {
    "defend_the_center": DefendTheCenterShaper,
    "deadly_corridor": DeadlyCorridorShaper,
    "health_gathering": HealthGatheringShaper,
}


def make_reward_shaper(scenario: str, reward_config: Mapping[str, Any] | None = None) -> RewardShaper:
    """Instantiate the reward shaper selected by ``reward_config``.

    ``reward_config`` is the ``reward`` section of a run configuration:
    ``{"mode": "shaped" | "native", "weights": {...}}``.
    """
    cfg = dict(reward_config or {})
    mode = str(cfg.get("mode", "shaped")).lower()
    weights = cfg.get("weights") or {}
    if not isinstance(weights, Mapping):
        raise TypeError("reward.weights must be a mapping of name -> number")

    if mode == "native":
        return NativeRewardShaper(weights)
    if mode == "shaped":
        if scenario not in SHAPER_REGISTRY:
            raise ValueError(
                f"No reward shaper registered for scenario {scenario!r}. "
                f"Available: {sorted(SHAPER_REGISTRY)}"
            )
        return SHAPER_REGISTRY[scenario](weights)
    raise ValueError(f"Unknown reward mode {mode!r}; expected 'shaped' or 'native'")
