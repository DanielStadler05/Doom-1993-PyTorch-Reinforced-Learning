"""Evaluate a trained PPO agent (or random baseline) on a ViZDoom scenario.

Examples
--------
    python evaluate.py --model results/runs/defend_the_center_shaped/final_model.zip --episodes 30
    python evaluate.py --model results/runs/defend_the_center_shaped/final_model.zip \
        --episodes 30 --video results/videos/agent.mp4 --video-episodes 2
    python evaluate.py --random --config configs/defend_the_center_shaped.yaml --episodes 30

The configuration (scenario, observation mode, reward shaping) is read from
``--config`` or discovered next to the model (``<run>/config.yaml``).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from doom_rl.config import TrainConfig
from doom_rl.utils import write_json


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Evaluate a trained agent or a random policy on ViZDoom.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--model", default=None, help="Path to a Stable-Baselines3 .zip model")
    p.add_argument("--random", action="store_true", help="Evaluate a uniform-random policy instead of a model")
    p.add_argument("--config", default=None, help="Run configuration YAML (default: found next to the model)")
    p.add_argument("--episodes", type=int, default=30, help="Number of evaluation episodes")
    p.add_argument("--seed", type=int, default=12345, help="Base seed; episode i uses seed + i")
    p.add_argument("--stochastic", action="store_true", help="Sample actions instead of taking the argmax")
    p.add_argument("--device", default="auto", help="Torch device for model inference")
    p.add_argument("--out", default=None, help="Output JSON path (default: results/eval/<label>.json)")
    p.add_argument("--label", default=None, help="Label stored in the JSON and used for the default filename")
    p.add_argument("--video", default=None, help="Optional MP4 path for recorded episodes")
    p.add_argument("--video-episodes", type=int, default=1, help="How many (first) episodes to record")
    p.add_argument("--video-fps", type=float, default=17.5, help="Playback FPS of the recorded video")
    p.add_argument("--no-overlay", action="store_true", help="Do not draw a HUD overlay on video frames")
    p.add_argument("--no-tune", action="store_true", help="Disable the Windows performance workaround")
    return p.parse_args(argv)


def _find_config(model_path: Path | None) -> Path | None:
    if model_path is None:
        return None
    for parent in [model_path.parent, *model_path.parents]:
        candidate = parent / "config.yaml"
        if candidate.is_file():
            return candidate
    return None


def _label_from_args(args: argparse.Namespace, model_path: Path | None) -> str:
    if args.label:
        return args.label
    if args.random:
        return "random_policy"
    if model_path is not None:
        if model_path.parent.name in ("best_model", "checkpoints"):
            return f"{model_path.parent.parent.name}_{model_path.stem}"
        return model_path.parent.name if model_path.name in ("final_model.zip", "best_model.zip") else model_path.stem
    return "evaluation"


def _summary_stats(episodes: list[dict[str, Any]]) -> dict[str, Any]:
    keys = [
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
    ]
    summary: dict[str, Any] = {"episodes": len(episodes)}
    for key in keys:
        values = np.asarray([float(ep.get(key, 0.0)) for ep in episodes], dtype=np.float64)
        summary[key] = {
            "mean": float(values.mean()),
            "std": float(values.std()),
            "min": float(values.min()),
            "max": float(values.max()),
            "median": float(np.median(values)),
        }
    reasons = [ep.get("end_reason", "unknown") for ep in episodes]
    for reason in ("death", "timeout", "objective"):
        summary[f"rate_{reason}"] = float(np.mean([r == reason for r in reasons]))
    # Mean of each reward component (useful to audit the shaping).
    comp_names: set[str] = set()
    for ep in episodes:
        comp_names.update((ep.get("reward_components") or {}).keys())
    summary["reward_components_mean"] = {
        name: float(np.mean([float((ep.get("reward_components") or {}).get(name, 0.0)) for ep in episodes]))
        for name in sorted(comp_names)
    }
    return summary


def _overlay(frame: np.ndarray, text: str) -> np.ndarray:
    import cv2

    img = frame.copy()
    cv2.putText(img, text, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def _print_report(label: str, summary: dict[str, Any]) -> None:
    def fmt(key: str) -> str:
        s = summary[key]
        return f"{s['mean']:8.2f} +/- {s['std']:5.2f}  [{s['min']:.1f}, {s['max']:.1f}]"

    print("\n" + "=" * 72)
    print(f"Evaluation: {label}  ({summary['episodes']} episodes)")
    print("-" * 72)
    print(f"  episode reward      {fmt('reward')}")
    print(f"  native ViZDoom rew  {fmt('native_reward')}")
    print(f"  kills / episode     {fmt('kills')}")
    print(f"  hit accuracy        {fmt('accuracy')}")
    print(f"  shots / episode     {fmt('shots')}")
    print(f"  damage dealt        {fmt('damage_dealt')}")
    print(f"  damage taken        {fmt('damage_taken')}")
    print(f"  episode length      {fmt('steps')} steps ({summary['game_time_s']['mean']:.1f} s game time)")
    print(f"  final health        {fmt('final_health')}")
    print(
        "  end reasons         "
        f"death={summary['rate_death']*100:.0f}%  timeout={summary['rate_timeout']*100:.0f}%  "
        f"objective={summary['rate_objective']*100:.0f}%"
    )
    comps = summary.get("reward_components_mean", {})
    if comps:
        print("  reward components   " + "  ".join(f"{k}={v:+.2f}" for k, v in comps.items()))
    print("=" * 72 + "\n")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    model_path = Path(args.model) if args.model else None
    if model_path is None and not args.random:
        raise SystemExit("Provide --model PATH (or --random for a random-policy baseline).")
    if model_path is not None and not model_path.is_file():
        raise SystemExit(f"Model file not found: {model_path}")

    config_path = Path(args.config) if args.config else _find_config(model_path)
    if config_path is None or not config_path.is_file():
        raise SystemExit("Could not locate config.yaml; pass --config PATH explicitly.")
    cfg = TrainConfig.from_yaml(config_path)
    label = _label_from_args(args, model_path)

    # Imports after argument/config handling so --help is fast.
    import cv2

    from doom_rl.env import ViZDoomEnv
    from doom_rl.sysperf import (
        optimize_current_process,
        pin_current_process,
        plan_core_assignments,
    )

    env_cfg = cfg.env.__dict__.copy()
    reward_cfg = {"mode": cfg.reward.mode, "weights": dict(cfg.reward.weights)}

    if not args.no_tune:
        plan = plan_core_assignments(1, subprocess=False)
        optimize_current_process()
        pin_current_process(plan["controller"])
        engine_core = plan["engines"][0]
    else:
        engine_core = None

    model = None
    deterministic = not args.stochastic
    if model_path is not None:
        from stable_baselines3 import PPO

        model = PPO.load(str(model_path), device=args.device)

    render_mode = "rgb_array" if args.video else None
    env = ViZDoomEnv(
        env_config=env_cfg,
        reward_config=reward_cfg,
        render_mode=render_mode,
        seed=args.seed,
        engine_core=engine_core,
    )

    video_writer = None
    video_path = Path(args.video) if args.video else None
    if video_path is not None:
        video_path.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        video_writer = cv2.VideoWriter(str(video_path), fourcc, float(args.video_fps), (320, 240))

    episodes: list[dict[str, Any]] = []
    rng = np.random.default_rng(args.seed)
    start_time = time.time()
    try:
        for ep_idx in range(int(args.episodes)):
            ep_seed = int(args.seed + ep_idx)
            obs, info = env.reset(seed=ep_seed)
            record = video_writer is not None and ep_idx < int(args.video_episodes)
            frames: list[np.ndarray] = []
            if record:
                frame = env.render()
                if frame is not None:
                    text = "" if args.no_overlay else f"PPO | ep {ep_idx + 1} | health {info['game_vars'].get('HEALTH', 0):.0f}"
                    frames.append(_overlay(frame, text) if text else frame.copy())

            done = False
            info: dict[str, Any] = {}
            while not done:
                if args.random:
                    action = int(rng.integers(env.action_space.n))
                else:
                    action, _ = model.predict(obs, deterministic=deterministic)
                    action = int(np.asarray(action).reshape(-1)[0])
                obs, reward, terminated, truncated, info = env.step(action)
                done = bool(terminated or truncated)
                if record:
                    frame = env.render()
                    if frame is not None:
                        gv = info.get("game_vars", {})
                        text = (
                            ""
                            if args.no_overlay
                            else f"kills {gv.get('KILLCOUNT', 0):.0f} | health {max(gv.get('HEALTH', 0), 0):.0f} | "
                            f"r {reward:+.2f}"
                        )
                        frames.append(_overlay(frame, text) if text else frame.copy())

            ep = dict(info.get("episode_summary", {}))
            ep["episode"] = ep_idx
            ep["seed"] = ep_seed
            episodes.append(ep)

            if record and frames:
                for frame in frames:
                    video_writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))

            print(
                f"[eval] episode {ep_idx + 1:3d}/{args.episodes}: "
                f"reward={ep.get('reward', 0.0):+7.2f} native={ep.get('native_reward', 0.0):+7.2f} "
                f"kills={ep.get('kills', 0.0):4.0f} acc={ep.get('accuracy', 0.0):.2f} "
                f"len={ep.get('steps', 0):3d} end={ep.get('end_reason')}",
                flush=True,
            )
    finally:
        env.close()
        if video_writer is not None:
            video_writer.release()

    summary = _summary_stats(episodes)
    elapsed = time.time() - start_time
    summary["wall_time_s"] = round(elapsed, 1)
    _print_report(label, summary)

    out_path = Path(args.out) if args.out else Path(cfg.output_dir) / "eval" / f"{label}.json"
    payload = {
        "label": label,
        "model": str(model_path) if model_path else None,
        "policy": "random" if args.random else "ppo",
        "config_path": str(config_path),
        "scenario": cfg.env.scenario,
        "obs_mode": cfg.env.obs_mode,
        "reward_mode": cfg.reward.mode,
        "deterministic": not args.stochastic,
        "episodes_requested": int(args.episodes),
        "seed": int(args.seed),
        "summary": summary,
        "episodes": episodes,
    }
    write_json(out_path, payload)
    if video_path is not None:
        print(f"[eval] Video saved to {video_path.resolve()} ({args.video_fps:g} fps playback)")
    print(f"[eval] Results written to {out_path.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
