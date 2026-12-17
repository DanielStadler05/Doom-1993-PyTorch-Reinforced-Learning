"""Watch a trained PPO agent play ViZDoom live in a window.

Example
-------
    python play.py --model results/runs/defend_the_center_shaped/final_model.zip --episodes 3

The ViZDoom window is paced at real game speed (35 tics/s).  Keep the window
focused while it runs on Windows.  Press Ctrl+C in the terminal to stop.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from doom_rl.config import TrainConfig


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Watch a trained PPO agent play ViZDoom live.")
    p.add_argument("--model", required=True, help="Path to a Stable-Baselines3 .zip model")
    p.add_argument("--config", default=None, help="Run configuration YAML (default: found next to the model)")
    p.add_argument("--episodes", type=int, default=3, help="Number of episodes to play (0 = endless)")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--stochastic", action="store_true", help="Sample actions instead of taking the argmax")
    p.add_argument("--device", default="auto")
    return p.parse_args(argv)


def _find_config(model_path: Path) -> Path | None:
    for parent in [model_path.parent, *model_path.parents]:
        candidate = parent / "config.yaml"
        if candidate.is_file():
            return candidate
    return None


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    model_path = Path(args.model)
    if not model_path.is_file():
        raise SystemExit(f"Model file not found: {model_path}")
    config_path = Path(args.config) if args.config else _find_config(model_path)
    if config_path is None or not config_path.is_file():
        raise SystemExit("Could not locate config.yaml; pass --config PATH explicitly.")

    cfg = TrainConfig.from_yaml(config_path)

    from stable_baselines3 import PPO

    from doom_rl.env import ViZDoomEnv

    env_cfg = cfg.env.__dict__.copy()
    reward_cfg = {"mode": cfg.reward.mode, "weights": dict(cfg.reward.weights)}
    model = PPO.load(str(model_path), device=args.device)

    # render_mode="human" makes ViZDoom show its own game window.
    env = ViZDoomEnv(
        env_config=env_cfg,
        reward_config=reward_cfg,
        render_mode="human",
        seed=args.seed,
    )
    frame_time = cfg.env.frame_skip / 35.0  # real-time pacing

    try:
        ep_idx = 0
        while args.episodes == 0 or ep_idx < args.episodes:
            ep_idx += 1
            obs, _ = env.reset(seed=args.seed + ep_idx - 1)
            done = False
            next_tick = time.perf_counter()
            info: dict = {}
            while not done:
                action, _ = model.predict(obs, deterministic=not args.stochastic)
                action = int(np.asarray(action).reshape(-1)[0])
                obs, reward, terminated, truncated, info = env.step(action)
                done = bool(terminated or truncated)
                next_tick += frame_time
                delay = next_tick - time.perf_counter()
                if delay > 0:
                    time.sleep(delay)
                else:
                    next_tick = time.perf_counter()
            s = info.get("episode_summary", {})
            print(
                f"[play] episode {ep_idx}: reward={s.get('reward', 0.0):+.2f} "
                f"kills={s.get('kills', 0.0):.0f} accuracy={s.get('accuracy', 0.0):.2f} "
                f"steps={s.get('steps', 0)} end={s.get('end_reason')}",
                flush=True,
            )
            if args.episodes and ep_idx < args.episodes:
                time.sleep(1.0)
    except KeyboardInterrupt:
        print("\n[play] Interrupted by user.")
    finally:
        env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
