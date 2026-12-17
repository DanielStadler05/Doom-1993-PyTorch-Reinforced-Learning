"""Training callbacks: per-episode CSV log, rolling metrics and TensorBoard scalars."""

from __future__ import annotations

import csv
from collections import deque
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

EPISODE_FIELDS = [
    "timesteps",
    "episode",
    "reward",
    "native_reward",
    "steps",
    "game_time_s",
    "kills",
    "hits",
    "shots",
    "accuracy",
    "damage_dealt",
    "damage_taken",
    "final_health",
    "final_ammo",
    "died",
    "end_reason",
]

METRIC_FIELDS = [
    "timesteps",
    "episodes",
    "window",
    "reward_mean",
    "reward_std",
    "native_reward_mean",
    "length_mean",
    "kills_mean",
    "hits_mean",
    "shots_mean",
    "accuracy_mean",
    "damage_dealt_mean",
    "damage_taken_mean",
    "death_rate",
]


def aggregate_episodes(episodes: Sequence[dict[str, Any]]) -> dict[str, float]:
    """Mean/std statistics over a sequence of episode summaries."""

    def col(key: str) -> np.ndarray:
        return np.asarray([float(e.get(key, 0.0)) for e in episodes], dtype=np.float64)

    rewards = col("reward")
    return {
        "reward_mean": float(rewards.mean()),
        "reward_std": float(rewards.std()),
        "native_reward_mean": float(col("native_reward").mean()),
        "length_mean": float(col("steps").mean()),
        "kills_mean": float(col("kills").mean()),
        "hits_mean": float(col("hits").mean()),
        "shots_mean": float(col("shots").mean()),
        "accuracy_mean": float(col("accuracy").mean()),
        "damage_dealt_mean": float(col("damage_dealt").mean()),
        "damage_taken_mean": float(col("damage_taken").mean()),
        "death_rate": float(np.mean([1.0 if e.get("died") else 0.0 for e in episodes])),
    }


class MetricsCallback(BaseCallback):
    """Write ``episodes.csv`` (every finished episode) and ``metrics.csv`` (rolling window).

    Episode summaries are produced by :class:`doom_rl.env.ViZDoomEnv` in
    ``info["episode_summary"]`` and travel through ``VecMonitor`` to the
    callback.  Rolling means are additionally recorded to the SB3 logger
    (and therefore TensorBoard) under ``episode/*``.
    """

    def __init__(
        self,
        episodes_csv: str | Path,
        metrics_csv: str | Path,
        window: int = 50,
        log_every_episodes: int = 10,
        verbose: int = 0,
    ) -> None:
        super().__init__(verbose)
        self.episodes_csv = Path(episodes_csv)
        self.metrics_csv = Path(metrics_csv)
        self.window = max(1, int(window))
        self.log_every_episodes = max(1, int(log_every_episodes))
        self._recent: deque[dict[str, Any]] = deque(maxlen=self.window)
        self._episodes = 0
        self._next_log_at = self.log_every_episodes
        self._last_logged_episode = 0
        self._ep_file = None
        self._ep_writer = None
        self._metrics_file = None
        self._metrics_writer = None

    # ------------------------------------------------------------------ hooks
    def _on_training_start(self) -> None:
        self.episodes_csv.parent.mkdir(parents=True, exist_ok=True)
        new_episodes_file = not self.episodes_csv.exists()
        self._ep_file = open(self.episodes_csv, "a", newline="", encoding="utf-8")
        self._ep_writer = csv.DictWriter(self._ep_file, fieldnames=EPISODE_FIELDS)
        if new_episodes_file:
            self._ep_writer.writeheader()

        new_metrics_file = not self.metrics_csv.exists()
        self._metrics_file = open(self.metrics_csv, "a", newline="", encoding="utf-8")
        self._metrics_writer = csv.DictWriter(self._metrics_file, fieldnames=METRIC_FIELDS)
        if new_metrics_file:
            self._metrics_writer.writeheader()

    def _on_step(self) -> bool:
        dones = self.locals.get("dones")
        infos = self.locals.get("infos")
        if dones is None or infos is None:
            return True

        for done, info in zip(dones, infos):
            if not done or not isinstance(info, dict):
                continue
            summary = info.get("episode_summary")
            if summary is None:
                continue
            self._episodes += 1
            self._recent.append(summary)
            row = {"timesteps": int(self.num_timesteps), "episode": self._episodes}
            for key in EPISODE_FIELDS[2:]:
                row[key] = summary.get(key, "")
            self._ep_writer.writerow(row)

        if self._episodes > 0 and self._episodes >= self._next_log_at:
            self._write_metrics_row(log_to_sb=True)
            self._next_log_at = (self._episodes // self.log_every_episodes + 1) * self.log_every_episodes
        return True

    def _on_training_end(self) -> None:
        # Flush a final row if episodes finished since the last rolling update.
        if self._episodes > self._last_logged_episode and self._recent:
            self._write_metrics_row(log_to_sb=False)
        for fh in (self._ep_file, self._metrics_file):
            if fh is not None:
                try:
                    fh.flush()
                    fh.close()
                except Exception:
                    pass
        self._ep_file = self._metrics_file = None

    # ---------------------------------------------------------------- helpers
    def _write_metrics_row(self, log_to_sb: bool) -> None:
        agg = aggregate_episodes(list(self._recent))
        row = {
            "timesteps": int(self.num_timesteps),
            "episodes": self._episodes,
            "window": len(self._recent),
            **agg,
        }
        self._metrics_writer.writerow(row)
        self._ep_file.flush()
        self._metrics_file.flush()
        self._last_logged_episode = self._episodes
        if log_to_sb:
            for key, value in agg.items():
                self.logger.record(f"episode/{key}", float(value))
