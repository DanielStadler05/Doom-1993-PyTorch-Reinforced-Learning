"""Gymnasium environment wrapping a ViZDoom scenario.

The environment is deliberately free of PyTorch / Stable-Baselines3 imports
so that it can be used inside spawned worker processes without loading a
deep-learning stack in every worker.

Observations
------------
``obs_mode="pixels"``
    Stack of ``frame_stack`` preprocessed frames, channel-first ``uint8``.
    Each ViZDoom RGB frame (240x320x3) is optionally cropped, converted to
    grayscale (``obs_color="gray"``) or kept in colour (``obs_color="rgb"``),
    resized to ``img_size`` and stacked along the channel axis, giving shape
    ``(frame_stack * channels, height, width)``.
``obs_mode="state"``
    Normalised vector of game variables (positions, angle, health, ammo,
    counters, ...), ``float32`` with shape ``(13,)`` in ``[-1, 1]``.

Rewards
-------
The reward comes from a :class:`doom_rl.rewards.RewardShaper`: either the
native ViZDoom reward (``mode="native"``) or a custom shaped reward
(``mode="shaped"``) computed from game-variable deltas.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any, Mapping

import cv2
import gymnasium as gym
import numpy as np
import vizdoom as vzd
from gymnasium import spaces

from .rewards import (
    TRACKED_VARIABLES,
    RewardShaper,
    is_dead,
    make_reward_shaper,
    shots_fired,
)
from .sysperf import tune_engine_processes

SCENARIO_DIR = Path(vzd.__file__).resolve().parent / "scenarios"
TICRATE = 35.0  # Doom runs at 35 tics per second


def _parse_img_size(value: Any) -> tuple[int, int]:
    if isinstance(value, (list, tuple)):
        if len(value) != 2:
            raise ValueError(f"img_size must be an int or [height, width], got {value!r}")
        height, width = int(value[0]), int(value[1])
    else:
        height = width = int(value)
    if height < 36 or width < 36:
        raise ValueError(f"img_size dimensions must be >= 36 for NatureCNN, got {(height, width)}")
    return height, width


# --------------------------------------------------------------------------- #
# Discrete action sets: (name, list of ViZDoom buttons held for frame_skip tics)
# --------------------------------------------------------------------------- #
_DEFEND_SINGLE_BUTTON: list[tuple[str, list[str]]] = [
    # Classic ViZDoom setup: exactly one button per step, no combined turn+shoot.
    ("turn_left", ["TURN_LEFT"]),
    ("turn_right", ["TURN_RIGHT"]),
    ("attack", ["ATTACK"]),
]

_DEFEND_SINGLE_BUTTON_ATTACK_FIRST: list[tuple[str, list[str]]] = [
    ("attack", ["ATTACK"]),
    ("turn_left", ["TURN_LEFT"]),
    ("turn_right", ["TURN_RIGHT"]),
]

_DEFEND_COMBOS: list[tuple[str, list[str]]] = [
    ("noop", []),
    ("turn_left", ["TURN_LEFT"]),
    ("turn_right", ["TURN_RIGHT"]),
    ("attack", ["ATTACK"]),
    ("turn_left_attack", ["TURN_LEFT", "ATTACK"]),
    ("turn_right_attack", ["TURN_RIGHT", "ATTACK"]),
]

_CORRIDOR_ACTIONS: list[tuple[str, list[str]]] = [
    ("noop", []),
    ("forward", ["MOVE_FORWARD"]),
    ("forward_attack", ["MOVE_FORWARD", "ATTACK"]),
    ("backward", ["MOVE_BACKWARD"]),
    ("backward_attack", ["MOVE_BACKWARD", "ATTACK"]),
    ("turn_left", ["TURN_LEFT"]),
    ("turn_right", ["TURN_RIGHT"]),
    ("attack", ["ATTACK"]),
    ("forward_turn_left", ["MOVE_FORWARD", "TURN_LEFT"]),
    ("forward_turn_right", ["MOVE_FORWARD", "TURN_RIGHT"]),
    ("turn_left_attack", ["TURN_LEFT", "ATTACK"]),
    ("turn_right_attack", ["TURN_RIGHT", "ATTACK"]),
    ("strafe_left", ["MOVE_LEFT"]),
    ("strafe_right", ["MOVE_RIGHT"]),
    ("forward_turn_left_attack", ["MOVE_FORWARD", "TURN_LEFT", "ATTACK"]),
    ("forward_turn_right_attack", ["MOVE_FORWARD", "TURN_RIGHT", "ATTACK"]),
]

_HEALTH_GATHERING_ACTIONS: list[tuple[str, list[str]]] = [
    ("noop", []),
    ("forward", ["MOVE_FORWARD"]),
    ("turn_left", ["TURN_LEFT"]),
    ("turn_right", ["TURN_RIGHT"]),
    ("forward_turn_left", ["MOVE_FORWARD", "TURN_LEFT"]),
    ("forward_turn_right", ["MOVE_FORWARD", "TURN_RIGHT"]),
]

# scenario -> action set name ("default" resolves through DEFAULT_ACTION_SET) -> actions
ACTION_SETS: dict[str, dict[str, list[tuple[str, list[str]]]]] = {
    "defend_the_center": {
        "single_button": _DEFEND_SINGLE_BUTTON,
        "single_button_attack_first": _DEFEND_SINGLE_BUTTON_ATTACK_FIRST,
        "combos": _DEFEND_COMBOS,
    },
    "deadly_corridor": {"default": _CORRIDOR_ACTIONS},
    "health_gathering": {"default": _HEALTH_GATHERING_ACTIONS},
}
DEFAULT_ACTION_SET: dict[str, str] = {
    "defend_the_center": "single_button",
    "deadly_corridor": "default",
    "health_gathering": "default",
}

STATE_FEATURE_NAMES: tuple[str, ...] = (
    "health",
    "ammo",
    "kills",
    "hits",
    "damage_dealt",
    "damage_taken",
    "armor",
    "pos_x",
    "pos_y",
    "sin_angle",
    "cos_angle",
    "dead",
    "time_remaining",
)


def resolve_action_set(scenario: str, action_set: str = "default") -> tuple[str, list[tuple[str, list[str]]]]:
    """Resolve ``action_set`` for a scenario, returning ``(name, action_defs)``."""
    if scenario not in ACTION_SETS:
        raise ValueError(f"Unsupported scenario {scenario!r}. Supported: {sorted(ACTION_SETS)}")
    name = DEFAULT_ACTION_SET[scenario] if action_set == "default" else action_set
    available = ACTION_SETS[scenario]
    if name not in available:
        raise ValueError(
            f"Action set {name!r} is not available for scenario {scenario!r}. "
            f"Available: {sorted(available)}"
        )
    return name, available[name]


def _clip(value: float, lo: float = -1.0, hi: float = 1.0) -> float:
    return float(min(hi, max(lo, value)))


class ViZDoomEnv(gym.Env):
    """Single-scenario ViZDoom environment with custom reward support."""

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": TICRATE / 4.0}

    def __init__(
        self,
        env_config: Mapping[str, Any] | None = None,
        reward_config: Mapping[str, Any] | None = None,
        render_mode: str | None = None,
        seed: int | None = None,
        engine_core: int | None = None,
    ) -> None:
        super().__init__()
        cfg = dict(env_config or {})

        self.scenario = str(cfg.get("scenario", "defend_the_center"))
        self.obs_mode = str(cfg.get("obs_mode", "pixels")).lower()
        if self.obs_mode not in ("pixels", "state"):
            raise ValueError(f"obs_mode must be 'pixels' or 'state', got {self.obs_mode!r}")
        self.frame_stack = int(cfg.get("frame_stack", 1))
        self.frame_skip = int(cfg.get("frame_skip", 4))
        self.img_height, self.img_width = _parse_img_size(cfg.get("img_size", 84))
        self.obs_color = str(cfg.get("obs_color", "gray")).lower()
        if self.obs_color not in ("gray", "rgb"):
            raise ValueError(f"obs_color must be 'gray' or 'rgb', got {self.obs_color!r}")
        self.crop_top = int(cfg.get("crop_top", 0))
        self.crop_bottom = int(cfg.get("crop_bottom", 0))
        self.crop_sides = int(cfg.get("crop_sides", 0))
        if min(self.crop_top, self.crop_bottom, self.crop_sides) < 0:
            raise ValueError("crop_top, crop_bottom and crop_sides must be >= 0")
        if self.frame_skip < 1:
            raise ValueError("frame_skip must be >= 1")
        if self.frame_stack < 1:
            raise ValueError("frame_stack must be >= 1")
        self.metadata = {"render_modes": ["human", "rgb_array"], "render_fps": TICRATE / self.frame_skip}

        self.action_set_name, action_defs = resolve_action_set(
            self.scenario, str(cfg.get("action_set", "default"))
        )

        if render_mode is not None and render_mode not in ("human", "rgb_array"):
            raise ValueError(f"Unsupported render_mode {render_mode!r}")
        self.render_mode = render_mode
        self._max_steps = cfg.get("max_episode_steps")
        if self._max_steps is not None:
            self._max_steps = int(self._max_steps)

        # ------------------------------------------------------------------ SDL
        # Must be configured before DoomGame.init().  Headless modes force the
        # dummy SDL video/audio drivers so no window is opened by workers.
        if render_mode == "human":
            os.environ.pop("SDL_VIDEODRIVER", None)
            os.environ.pop("SDL_AUDIODRIVER", None)
        else:
            os.environ["SDL_VIDEODRIVER"] = "dummy"
            os.environ["SDL_AUDIODRIVER"] = "dummy"

        # ------------------------------------------------------------ ViZDoom
        game = vzd.DoomGame()
        game.load_config(str(SCENARIO_DIR / f"{self.scenario}.cfg"))
        if cfg.get("doom_skill") is not None:
            game.set_doom_skill(int(cfg["doom_skill"]))
        if cfg.get("episode_timeout") is not None:
            game.set_episode_timeout(int(cfg["episode_timeout"]))

        game.set_window_visible(render_mode == "human")
        game.set_sound_enabled(False)
        game.set_console_enabled(False)
        game.set_render_hud(bool(cfg.get("render_hud", False)))
        game.set_render_weapon(bool(cfg.get("render_weapon", True)))
        game.set_render_crosshair(bool(cfg.get("render_crosshair", False)))
        game.set_render_particles(bool(cfg.get("render_particles", True)))
        game.set_render_decals(bool(cfg.get("render_decals", True)))
        game.set_render_screen_flashes(bool(cfg.get("screen_flashes", False)))
        game.set_render_messages(False)
        # RGB24 keeps colour frames available for observations, videos and
        # rendering; grayscale observations are converted below.
        game.set_screen_format(vzd.ScreenFormat.RGB24)

        # Register the game variables used for reward shaping and logging.
        self._tracked: list[str] = []
        for name in TRACKED_VARIABLES:
            try:
                game.add_available_game_variable(getattr(vzd.GameVariable, name))
                self._tracked.append(name)
            except Exception:  # pragma: no cover - defensive, all names should exist
                continue
        self._game_var_enums = {name: getattr(vzd.GameVariable, name) for name in self._tracked}

        self._seed = seed
        if seed is not None:
            game.set_seed(int(seed) % 2147483647 or 1)

        game.init()
        self._game = game
        self.episode_timeout_tics = int(game.get_episode_timeout())

        # Validate crops against the actual screen size of this scenario.
        self._screen_h = int(game.get_screen_height())
        self._screen_w = int(game.get_screen_width())
        if self.crop_top + self.crop_bottom >= self._screen_h:
            raise ValueError(
                f"crop_top + crop_bottom ({self.crop_top}+{self.crop_bottom}) must be < screen height {self._screen_h}"
            )
        if 2 * self.crop_sides >= self._screen_w:
            raise ValueError(f"2 * crop_sides ({2 * self.crop_sides}) must be < screen width {self._screen_w}")

        # Windows performance workaround: disable power throttling for the
        # engine process (vizdoom.exe) and optionally pin it to a CPU core.
        # No-op on other platforms.
        tune_engine_processes(engine_core=engine_core)

        # ------------------------------------------------------------- actions
        self._button_names = [str(b).split(".")[-1] for b in game.get_available_buttons()]
        button_index = {name: i for i, name in enumerate(self._button_names)}
        self.action_names: list[str] = [name for name, _ in action_defs]
        self._action_vectors: list[list[int]] = []
        for name, buttons in action_defs:
            vector = [0] * len(self._button_names)
            for button in buttons:
                if button not in button_index:
                    raise ValueError(
                        f"Action {name!r} uses button {button!r}, which scenario "
                        f"{self.scenario!r} does not provide ({self._button_names})"
                    )
                vector[button_index[button]] = 1
            self._action_vectors.append(vector)
        self.action_space = spaces.Discrete(len(self._action_vectors))

        # -------------------------------------------------------- observations
        self._channels = 1 if self.obs_color == "gray" else 3
        if self.obs_mode == "pixels":
            self.observation_space = spaces.Box(
                low=0,
                high=255,
                shape=(self.frame_stack * self._channels, self.img_height, self.img_width),
                dtype=np.uint8,
            )
        else:
            self.observation_space = spaces.Box(
                low=-1.0, high=1.0, shape=(len(STATE_FEATURE_NAMES),), dtype=np.float32
            )

        # ------------------------------------------------------------- rewards
        self.reward_shaper: RewardShaper = make_reward_shaper(self.scenario, reward_config)

        # --------------------------------------------------------------- state
        self._frames = np.zeros(
            (self.frame_stack, self._channels, self.img_height, self.img_width), dtype=np.uint8
        )
        self._last_frame_rgb: np.ndarray | None = None
        self._prev_vars: dict[str, float] = {}
        self._curr_vars: dict[str, float] = {}
        self._needs_reset = True
        self._step_count = 0
        self._ep_return = 0.0
        self._ep_native_return = 0.0
        self._ep_shots = 0.0
        self._ep_reward_components: dict[str, float] = {}
        self._episode_index = 0

    # ------------------------------------------------------------------ helpers
    def _read_vars(self) -> dict[str, float]:
        game = self._game
        return {name: float(game.get_game_variable(var)) for name, var in self._game_var_enums.items()}

    def _grab_rgb(self) -> np.ndarray | None:
        """Return a copy of the current RGB frame, or None if unavailable."""
        state = self._game.get_state()
        if state is None or state.screen_buffer is None:
            return None
        return np.array(state.screen_buffer, dtype=np.uint8, copy=True)

    def _preprocess_frame(self, frame_rgb: np.ndarray) -> np.ndarray:
        """Crop, colour-convert and resize an RGB frame -> (channels, H, W) uint8."""
        frame = frame_rgb
        if self.crop_top or self.crop_bottom or self.crop_sides:
            bottom = self._screen_h - self.crop_bottom
            right = self._screen_w - self.crop_sides
            frame = frame[self.crop_top:bottom, self.crop_sides:right]
        if self.obs_color == "gray":
            img = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
            if img.shape[0] != self.img_height or img.shape[1] != self.img_width:
                img = cv2.resize(
                    img, (self.img_width, self.img_height), interpolation=cv2.INTER_AREA
                )
            return np.asarray(img, dtype=np.uint8)[None, :, :]

        img = np.ascontiguousarray(frame)
        if img.shape[0] != self.img_height or img.shape[1] != self.img_width:
            img = cv2.resize(
                img, (self.img_width, self.img_height), interpolation=cv2.INTER_AREA
            )
        # HWC -> CHW (channel-first, matching SB3's NatureCNN convention)
        return np.ascontiguousarray(np.transpose(img, (2, 0, 1)), dtype=np.uint8)

    def _pack_obs(self) -> np.ndarray:
        """Flatten frames/channels into a channel-first image array."""
        return self._frames.reshape(
            self.frame_stack * self._channels, self.img_height, self.img_width
        ).copy()

    def _time_remaining_fraction(self) -> float:
        if self.episode_timeout_tics <= 0:
            return 1.0
        try:
            t = float(self._game.get_episode_time())
        except Exception:  # pragma: no cover - defensive
            return 0.0
        return _clip(1.0 - t / float(self.episode_timeout_tics), 0.0, 1.0)

    def _state_vector(self, v: Mapping[str, float]) -> np.ndarray:
        ammo = float(v.get("SELECTED_WEAPON_AMMO", -1.0))
        if ammo < 0.0:
            ammo = float(v.get("AMMO2", 0.0))
        angle = math.radians(float(v.get("ANGLE", 0.0)))
        features = np.array(
            [
                _clip(float(v.get("HEALTH", 0.0)) / 100.0, -0.5, 1.0),
                _clip(max(0.0, ammo) / 100.0, 0.0, 1.0),
                _clip(float(v.get("KILLCOUNT", 0.0)) / 20.0, 0.0, 1.0),
                _clip(float(v.get("HITCOUNT", 0.0)) / 20.0, 0.0, 1.0),
                _clip(float(v.get("DAMAGECOUNT", 0.0)) / 500.0, 0.0, 1.0),
                _clip(float(v.get("DAMAGE_TAKEN", 0.0)) / 100.0, 0.0, 1.0),
                _clip(float(v.get("ARMOR", 0.0)) / 100.0, 0.0, 1.0),
                _clip(float(v.get("POSITION_X", 0.0)) / 1500.0, -1.0, 1.0),
                _clip(float(v.get("POSITION_Y", 0.0)) / 500.0, -1.0, 1.0),
                math.sin(angle),
                math.cos(angle),
                1.0 if is_dead(v) else 0.0,
                self._time_remaining_fraction(),
            ],
            dtype=np.float32,
        )
        np.clip(features, -1.0, 1.0, out=features)
        return features

    def _episode_summary(self, final_vars: Mapping[str, float], dead: bool, end_reason: str) -> dict[str, Any]:
        hits = float(final_vars.get("HITCOUNT", 0.0))
        shots = float(self._ep_shots)
        return {
            "reward": float(self._ep_return),
            "native_reward": float(self._ep_native_return),
            "steps": int(self._step_count),
            "game_time_s": round(self._step_count * self.frame_skip / TICRATE, 2),
            "kills": float(final_vars.get("KILLCOUNT", 0.0)),
            "hits": hits,
            "shots": shots,
            "accuracy": float(hits / shots) if shots > 0 else 0.0,
            "damage_dealt": float(final_vars.get("DAMAGECOUNT", 0.0)),
            "damage_taken": float(final_vars.get("DAMAGE_TAKEN", 0.0)),
            "final_health": float(final_vars.get("HEALTH", 0.0)),
            "final_ammo": float(final_vars.get("SELECTED_WEAPON_AMMO", 0.0)),
            "died": bool(dead),
            "end_reason": end_reason,
            "reward_components": {k: float(x) for k, x in self._ep_reward_components.items()},
        }

    @property
    def current_game_vars(self) -> dict[str, float]:
        """Most recent game-variable snapshot."""
        return dict(self._curr_vars)

    @property
    def last_frame_rgb(self) -> np.ndarray | None:
        return None if self._last_frame_rgb is None else self._last_frame_rgb.copy()

    # ---------------------------------------------------------------- gym API
    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        if seed is not None:
            # Seed the ZDoom RNG for the episode that is about to start.
            self._game.set_seed(int(seed) % 2147483647 or 1)

        self._game.new_episode()
        self._needs_reset = False
        self._episode_index += 1
        self.reward_shaper.reset()

        initial_vars = self._read_vars()
        self._prev_vars = initial_vars
        self._curr_vars = initial_vars
        self._step_count = 0
        self._ep_return = 0.0
        self._ep_native_return = 0.0
        self._ep_shots = 0.0
        self._ep_reward_components = {}

        need_frame = self.obs_mode == "pixels" or self.render_mode == "rgb_array"
        if need_frame:
            frame = self._grab_rgb()
            if frame is not None:
                self._last_frame_rgb = frame
                if self.obs_mode == "pixels":
                    processed = self._preprocess_frame(frame)
                    self._frames[:] = processed  # fill the whole stack with the first frame

        if self.obs_mode == "pixels":
            obs = self._pack_obs()
        else:
            obs = self._state_vector(initial_vars)
        return obs, {"game_vars": dict(initial_vars)}

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        if self._needs_reset:
            raise RuntimeError("Call reset() before step().")
        if self._game.is_episode_finished():
            raise RuntimeError("Episode is finished; call reset() before step().")

        action_idx = int(action)
        if not self.action_space.contains(action_idx):
            raise ValueError(f"Invalid action {action!r}; expected 0..{self.action_space.n - 1}")

        native_reward = float(
            self._game.make_action(self._action_vectors[action_idx], self.frame_skip)
        )
        curr_vars = self._read_vars()
        finished = bool(self._game.is_episode_finished())
        dead = is_dead(curr_vars)

        terminated = False
        truncated = False
        if finished:
            if dead or not self._game.is_episode_timeout_reached():
                terminated = True
            else:
                truncated = True

        self._step_count += 1
        if self._max_steps is not None and self._step_count >= self._max_steps and not finished:
            truncated = True

        reward, components = self.reward_shaper.compute(
            self._prev_vars,
            curr_vars,
            native_reward,
            terminated=terminated,
            truncated=truncated,
        )
        reward = float(reward)

        # Bookkeeping for episode summaries.
        self._ep_return += reward
        self._ep_native_return += native_reward
        self._ep_shots += shots_fired(self._prev_vars, curr_vars)
        for key, value in components.items():
            self._ep_reward_components[key] = self._ep_reward_components.get(key, 0.0) + float(value)

        # Observation for the next decision.
        need_frame = self.obs_mode == "pixels" or self.render_mode == "rgb_array"
        frame = None
        if need_frame and not finished:
            frame = self._grab_rgb()
            if frame is not None:
                self._last_frame_rgb = frame

        if self.obs_mode == "pixels":
            if frame is not None:
                self._frames[:-1] = self._frames[1:].copy()
                self._frames[-1] = self._preprocess_frame(frame)
            obs = self._pack_obs()
        else:
            obs = self._state_vector(curr_vars)

        end_reason: str | None = None
        if terminated:
            end_reason = "death" if dead else "objective"
        elif truncated:
            end_reason = "timeout"

        info: dict[str, Any] = {
            "game_vars": dict(curr_vars),
            "native_reward": native_reward,
            "reward_components": components,
            "end_reason": end_reason,
        }
        if end_reason is not None:
            info["episode_summary"] = self._episode_summary(curr_vars, dead, end_reason)

        self._prev_vars = curr_vars
        self._curr_vars = curr_vars
        return obs, reward, bool(terminated), bool(truncated), info

    def render(self):
        if self.render_mode == "rgb_array":
            return self.last_frame_rgb
        # render_mode == "human": ViZDoom renders into its own visible window.
        return None

    def close(self) -> None:
        game = getattr(self, "_game", None)
        if game is not None:
            try:
                game.close()
            finally:
                self._game = None
