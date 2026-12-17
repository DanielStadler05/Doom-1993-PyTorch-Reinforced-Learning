"""Typed configuration for training runs (YAML -> dataclasses).

A YAML file contains five sections: ``env``, ``reward``, ``ppo``, ``eval``
and ``logging`` plus the top-level ``run_name`` and ``output_dir`` keys.
Unknown keys raise an error so that typos never silently change an
experiment.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Mapping

import yaml

SUPPORTED_SCENARIOS = ("defend_the_center", "deadly_corridor", "health_gathering")
OBS_MODES = ("pixels", "state")
OBS_COLORS = ("gray", "rgb")
REWARD_MODES = ("shaped", "native")
ACTION_SET_NAMES = ("default", "single_button", "single_button_attack_first", "combos")


def parse_img_size(value: Any) -> tuple[int, int]:
    """Return ``(height, width)`` from an int (square) or a 2-element sequence."""
    if isinstance(value, (list, tuple)):
        if len(value) != 2:
            raise ValueError(f"env.img_size list must have exactly 2 entries [height, width], got {value!r}")
        h, w = int(value[0]), int(value[1])
    else:
        h = w = int(value)
    if h < 36 or w < 36:
        raise ValueError(f"env.img_size dimensions must be >= 36 (NatureCNN), got {(h, w)}")
    return h, w


def _build_section(cls: type, data: Mapping[str, Any] | None, section: str):
    if data is None:
        return cls()
    if not isinstance(data, Mapping):
        raise TypeError(f"Section '{section}' must be a mapping, got {type(data).__name__}")
    allowed = {f.name for f in fields(cls)}
    unknown = set(data) - allowed
    if unknown:
        raise ValueError(
            f"Unknown key(s) in section '{section}': {sorted(unknown)}. Allowed: {sorted(allowed)}"
        )
    return cls(**dict(data))


@dataclass
class EnvConfig:
    """ViZDoom environment and observation settings."""

    scenario: str = "defend_the_center"
    obs_mode: str = "pixels"          # "pixels" (stacked frames) or "state" (game variables)
    frame_stack: int = 1              # number of stacked frames (obs_mode="pixels")
    frame_skip: int = 4               # game tics per agent decision
    img_size: Any = 84                # int (square) or [height, width] after cropping
    obs_color: str = "gray"           # "gray" (1 channel) or "rgb" (3 channels)
    crop_top: int = 0                 # rows removed from the top of the 240x320 frame
    crop_bottom: int = 0              # rows removed from the bottom
    crop_sides: int = 0               # columns removed from the left and right
    render_hud: bool = False
    render_weapon: bool = True
    render_crosshair: bool = False
    render_particles: bool = True
    render_decals: bool = True
    screen_flashes: bool = False
    doom_skill: int | None = None     # None -> scenario default
    episode_timeout: int | None = None  # in tics; None -> scenario default
    action_set: str = "default"       # "default", "single_button" or "combos" (scenario dependent)
    max_episode_steps: int | None = None  # optional extra per-episode step cap


@dataclass
class RewardConfig:
    """Reward mode ("shaped" or "native") and weights for the shaped reward."""

    mode: str = "shaped"
    weights: dict[str, float] = field(default_factory=dict)


@dataclass
class PPOConfig:
    """Hyperparameters for Stable-Baselines3 PPO."""

    total_timesteps: int = 300_000
    n_envs: int = 8
    n_steps: int = 256                # rollout length per environment
    batch_size: int = 256
    n_epochs: int = 4
    learning_rate: float = 2.5e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    features_dim: int = 256           # CNN feature dimension (pixels mode)
    device: str = "auto"              # "auto", "cuda", "cpu"
    torch_num_threads: int = 1        # CPU threads for PyTorch (small models: 1 avoids contention)
    subprocess_envs: bool = True      # LightSubprocVecEnv (True) or in-process DummyVecEnv (False)
    seed: int = 42
    verbose: int = 1


@dataclass
class EvalConfig:
    """Periodic deterministic evaluation during training."""

    eval_freq: int = 25_000           # in env steps (set <= 0 to disable)
    n_eval_episodes: int = 10
    save_best: bool = True


@dataclass
class LoggingConfig:
    """Checkpointing and metrics logging."""

    checkpoint_freq: int = 50_000     # in env steps (set <= 0 to disable)
    log_every_episodes: int = 10      # write a rolling-window row every N finished episodes
    window: int = 50                  # rolling window size (episodes) for metrics.csv
    tensorboard: bool = True


@dataclass
class TrainConfig:
    """Complete configuration of one training run."""

    run_name: str = "run"
    output_dir: str = "results"
    env: EnvConfig = field(default_factory=EnvConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
    ppo: PPOConfig = field(default_factory=PPOConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)

    # ------------------------------------------------------------------ loading
    @classmethod
    def from_dict(cls, raw: Mapping[str, Any] | None) -> "TrainConfig":
        raw = dict(raw or {})
        allowed = {f.name for f in fields(cls)}
        unknown = set(raw) - allowed
        if unknown:
            raise ValueError(f"Unknown top-level key(s): {sorted(unknown)}. Allowed: {sorted(allowed)}")

        env = _build_section(EnvConfig, raw.get("env"), "env")

        reward_raw = dict(raw.get("reward") or {})
        reward_allowed = {"mode", "weights"}
        unknown_reward = set(reward_raw) - reward_allowed
        if unknown_reward:
            raise ValueError(
                f"Unknown key(s) in section 'reward': {sorted(unknown_reward)}. Allowed: {sorted(reward_allowed)}"
            )
        raw_weights = reward_raw.get("weights") or {}
        if not isinstance(raw_weights, Mapping):
            raise TypeError("reward.weights must be a mapping of name -> number")
        weights = {str(k): float(v) for k, v in raw_weights.items()}
        reward = RewardConfig(mode=str(reward_raw.get("mode", "shaped")), weights=weights)

        ppo = _build_section(PPOConfig, raw.get("ppo"), "ppo")
        eval_cfg = _build_section(EvalConfig, raw.get("eval"), "eval")
        logging_cfg = _build_section(LoggingConfig, raw.get("logging"), "logging")

        cfg = cls(
            run_name=str(raw.get("run_name", "run")),
            output_dir=str(raw.get("output_dir", "results")),
            env=env,
            reward=reward,
            ppo=ppo,
            eval=eval_cfg,
            logging=logging_cfg,
        )
        cfg.validate()
        return cfg

    @classmethod
    def from_yaml(cls, path: str | Path) -> "TrainConfig":
        with open(path, "r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh) or {}
        return cls.from_dict(raw)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_yaml(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            yaml.safe_dump(self.to_dict(), fh, sort_keys=False, allow_unicode=True)

    # -------------------------------------------------------------- validation
    def validate(self) -> None:
        e, p = self.env, self.ppo
        if e.scenario not in SUPPORTED_SCENARIOS:
            raise ValueError(f"Unsupported scenario {e.scenario!r}; choose from {SUPPORTED_SCENARIOS}")
        if e.obs_mode not in OBS_MODES:
            raise ValueError(f"obs_mode must be one of {OBS_MODES}, got {e.obs_mode!r}")
        if e.frame_skip < 1:
            raise ValueError("env.frame_skip must be >= 1")
        parse_img_size(e.img_size)
        if e.obs_color not in OBS_COLORS:
            raise ValueError(f"env.obs_color must be one of {OBS_COLORS}, got {e.obs_color!r}")
        if min(int(e.crop_top), int(e.crop_bottom), int(e.crop_sides)) < 0:
            raise ValueError("env.crop_top / crop_bottom / crop_sides must be >= 0")
        if e.frame_stack < 1:
            raise ValueError("env.frame_stack must be >= 1")
        if e.action_set not in ACTION_SET_NAMES:
            raise ValueError(f"env.action_set must be one of {ACTION_SET_NAMES}, got {e.action_set!r}")
        if e.doom_skill is not None and not 1 <= int(e.doom_skill) <= 5:
            raise ValueError("env.doom_skill must be between 1 and 5")
        if self.reward.mode not in REWARD_MODES:
            raise ValueError(f"reward.mode must be one of {REWARD_MODES}, got {self.reward.mode!r}")
        if p.total_timesteps < 1:
            raise ValueError("ppo.total_timesteps must be >= 1")
        if p.n_envs < 1:
            raise ValueError("ppo.n_envs must be >= 1")
        if p.n_steps < 2:
            raise ValueError("ppo.n_steps must be >= 2")
        batch = p.n_envs * p.n_steps
        if p.batch_size < 1 or p.batch_size > batch:
            raise ValueError(f"ppo.batch_size must be in [1, n_envs*n_steps={batch}]")
        if batch % p.batch_size != 0:
            raise ValueError(
                f"n_envs*n_steps ({batch}) must be divisible by batch_size ({p.batch_size})"
            )
        if not 0.0 <= p.gamma <= 1.0:
            raise ValueError("ppo.gamma must be in [0, 1]")
        if not 0.0 <= p.gae_lambda <= 1.0:
            raise ValueError("ppo.gae_lambda must be in [0, 1]")
        if not 0.0 <= p.clip_range <= 1.0:
            raise ValueError("ppo.clip_range must be in [0, 1]")
        if p.learning_rate <= 0:
            raise ValueError("ppo.learning_rate must be > 0")
        if int(p.torch_num_threads) < 1:
            raise ValueError("ppo.torch_num_threads must be >= 1")
        if self.eval.n_eval_episodes < 1:
            raise ValueError("eval.n_eval_episodes must be >= 1")
        if self.logging.log_every_episodes < 1 or self.logging.window < 1:
            raise ValueError("logging.log_every_episodes and logging.window must be >= 1")
        if not self.run_name or any(ch in self.run_name for ch in '<>:"/\\|?*'):
            raise ValueError("run_name must be a non-empty valid directory name")
