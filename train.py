"""Train a PPO agent on a ViZDoom scenario with optional custom reward shaping.

Examples
--------
    python train.py --config configs/defend_the_center_shaped.yaml
    python train.py --config configs/defend_the_center_shaped.yaml --run-name demo --timesteps 50000
    python train.py --config configs/deadly_corridor_shaped.yaml --device cpu

Heavy imports (PyTorch, Stable-Baselines3) happen inside :func:`main` so that
spawned environment workers, which re-import this file on Windows, stay light.
"""

from __future__ import annotations

import argparse
import platform
import shutil
import sys
import time
from pathlib import Path

from doom_rl.config import TrainConfig
from doom_rl.utils import set_global_seeds, write_json
from doom_rl.vec_env import make_vec_env


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train PPO (Stable-Baselines3) on a ViZDoom scenario.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--config", required=True, help="Path to a YAML run configuration")
    parser.add_argument("--run-name", default=None, help="Override run_name from the config")
    parser.add_argument("--timesteps", type=int, default=None, help="Override ppo.total_timesteps")
    parser.add_argument("--seed", type=int, default=None, help="Override ppo.seed")
    parser.add_argument("--n-envs", type=int, default=None, help="Override ppo.n_envs")
    parser.add_argument("--device", default=None, help="Override ppo.device (auto/cuda/cpu)")
    parser.add_argument("--output-dir", default=None, help="Override output directory")
    parser.add_argument("--resume", default=None, help="Continue training from a saved SB3 .zip model")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Delete an existing run directory with the same run_name before training",
    )
    parser.add_argument("--no-tensorboard", action="store_true", help="Disable TensorBoard logging")
    parser.add_argument(
        "--cpu-offset",
        type=int,
        default=None,
        help="Rotate the Windows CPU pinning plan (run several trainings side by side with disjoint cores)",
    )
    return parser.parse_args(argv)


def _apply_overrides(cfg: TrainConfig, args: argparse.Namespace) -> None:
    if args.run_name is not None:
        cfg.run_name = args.run_name
    if args.timesteps is not None:
        cfg.ppo.total_timesteps = int(args.timesteps)
    if args.seed is not None:
        cfg.ppo.seed = int(args.seed)
    if args.n_envs is not None:
        cfg.ppo.n_envs = int(args.n_envs)
    if args.device is not None:
        cfg.ppo.device = args.device
    if args.output_dir is not None:
        cfg.output_dir = args.output_dir
    if args.no_tensorboard:
        cfg.logging.tensorboard = False
    cfg.validate()


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = TrainConfig.from_yaml(args.config)
    _apply_overrides(cfg, args)
    if args.cpu_offset is not None:
        import os

        os.environ["DOOM_RL_CPU_OFFSET"] = str(int(args.cpu_offset))

    # Heavy imports only in the main process.
    import numpy as np
    import torch
    import stable_baselines3
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback

    from doom_rl.callbacks import MetricsCallback

    run_dir = Path(cfg.output_dir) / "runs" / cfg.run_name
    if run_dir.exists():
        if args.resume:
            pass  # continue writing into the existing run directory
        elif args.overwrite:
            shutil.rmtree(run_dir)
        elif any(run_dir.iterdir()):
            print(
                f"[error] Run directory already exists and is not empty: {run_dir}\n"
                "        Choose another --run-name or pass --overwrite.",
                file=sys.stderr,
            )
            return 2
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg.to_yaml(run_dir / "config.yaml")

    try:
        torch.set_num_threads(int(cfg.ppo.torch_num_threads))
    except Exception:
        pass
    try:
        torch.backends.cudnn.benchmark = True
    except Exception:
        pass

    seed = int(cfg.ppo.seed)
    set_global_seeds(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    env_cfg = cfg.env.__dict__.copy()
    reward_cfg = {"mode": cfg.reward.mode, "weights": dict(cfg.reward.weights)}
    n_envs = int(cfg.ppo.n_envs)

    start_time = time.time()
    run_info = {
        "run_name": cfg.run_name,
        "config_file": str(Path(args.config).resolve()),
        "config": cfg.to_dict(),
        "cli_args": vars(args),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torch_cuda_available": bool(torch.cuda.is_available()),
        "cuda_version": torch.version.cuda,
        "stable_baselines3": stable_baselines3.__version__,
        "numpy": np.__version__,
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    venv = make_vec_env(
        env_cfg,
        reward_cfg,
        n_envs=n_envs,
        seed=seed,
        subprocess=bool(cfg.ppo.subprocess_envs),
        render_mode=None,
    )
    eval_env = None
    try:
        if cfg.env.obs_mode == "pixels":
            policy = "CnnPolicy"
            policy_kwargs = {
                "features_extractor_kwargs": {"features_dim": int(cfg.ppo.features_dim)}
            }
        else:
            policy = "MlpPolicy"
            policy_kwargs = {"net_arch": {"pi": [128, 128], "vf": [128, 128]}}

        tensorboard_log = None
        if cfg.logging.tensorboard:
            tensorboard_log = str(run_dir / "tb")

        if args.resume:
            print(f"[train] Resuming from {args.resume}")
            model = PPO.load(args.resume, env=venv, device=cfg.ppo.device)
            model.tensorboard_log = tensorboard_log
            model.verbose = int(cfg.ppo.verbose)
            reset_num_timesteps = False
        else:
            model = PPO(
                policy,
                venv,
                learning_rate=float(cfg.ppo.learning_rate),
                n_steps=int(cfg.ppo.n_steps),
                batch_size=int(cfg.ppo.batch_size),
                n_epochs=int(cfg.ppo.n_epochs),
                gamma=float(cfg.ppo.gamma),
                gae_lambda=float(cfg.ppo.gae_lambda),
                clip_range=float(cfg.ppo.clip_range),
                ent_coef=float(cfg.ppo.ent_coef),
                vf_coef=float(cfg.ppo.vf_coef),
                max_grad_norm=float(cfg.ppo.max_grad_norm),
                policy_kwargs=policy_kwargs,
                tensorboard_log=tensorboard_log,
                seed=seed,
                device=cfg.ppo.device,
                verbose=int(cfg.ppo.verbose),
            )
            reset_num_timesteps = True

        run_info["device"] = str(model.device)
        run_info["policy"] = policy
        run_info["policy_kwargs"] = policy_kwargs
        run_info["n_envs"] = n_envs
        write_json(run_dir / "run_info.json", run_info)

        print(
            f"[train] run={cfg.run_name} scenario={cfg.env.scenario} obs={cfg.env.obs_mode} "
            f"reward={cfg.reward.mode} policy={policy} device={model.device} n_envs={n_envs} "
            f"timesteps={cfg.ppo.total_timesteps:,}"
        )
        print(f"[train] run directory: {run_dir.resolve()}")

        callbacks = [
            MetricsCallback(
                episodes_csv=run_dir / "episodes.csv",
                metrics_csv=run_dir / "metrics.csv",
                window=int(cfg.logging.window),
                log_every_episodes=int(cfg.logging.log_every_episodes),
            )
        ]

        if cfg.eval.eval_freq > 0:
            eval_env = make_vec_env(
                env_cfg,
                reward_cfg,
                n_envs=1,
                seed=seed + 10_000,
                subprocess=False,
                render_mode=None,
                pin_controller=False,  # keep the main process on its training core
            )
            eval_callback = EvalCallback(
                eval_env,
                best_model_save_path=str(run_dir / "best_model") if cfg.eval.save_best else None,
                log_path=str(run_dir / "eval"),
                eval_freq=max(int(cfg.eval.eval_freq) // n_envs, 1),
                n_eval_episodes=int(cfg.eval.n_eval_episodes),
                deterministic=True,
                render=False,
                verbose=1,
            )
            callbacks.append(eval_callback)

        if cfg.logging.checkpoint_freq > 0:
            callbacks.append(
                CheckpointCallback(
                    save_freq=max(int(cfg.logging.checkpoint_freq) // n_envs, 1),
                    save_path=str(run_dir / "checkpoints"),
                    name_prefix="ppo",
                    verbose=0,
                )
            )

        model.learn(
            total_timesteps=int(cfg.ppo.total_timesteps),
            callback=callbacks,
            reset_num_timesteps=reset_num_timesteps,
            tb_log_name="PPO",
            progress_bar=False,
        )

        final_path = run_dir / "final_model.zip"
        model.save(str(final_path))
        elapsed = time.time() - start_time
        run_info["elapsed_seconds"] = round(elapsed, 1)
        run_info["final_timesteps"] = int(model.num_timesteps)
        run_info["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        write_json(run_dir / "run_info.json", run_info)
        print(f"[train] Saved final model to {final_path.resolve()}")
        print(
            f"[train] Done: {int(model.num_timesteps):,} timesteps in {elapsed/60:.1f} min "
            f"({int(model.num_timesteps)/max(elapsed, 1e-9):,.0f} steps/s)"
        )
        return 0
    finally:
        try:
            venv.close()
        except Exception:
            pass
        if eval_env is not None:
            try:
                eval_env.close()
            except Exception:
                pass


if __name__ == "__main__":
    raise SystemExit(main())
