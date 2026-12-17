"""Vectorised environment factories with Windows performance tuning.

The module is import-safe for spawned workers (no PyTorch / SB3 imports at
module level).  Multi-process environments use :class:`LightSubprocVecEnv`,
whose workers never import a deep-learning stack.
"""

from __future__ import annotations

from typing import Any, Callable, Mapping

from .worker import EnvFactory


def make_env_fn(
    env_config: Mapping[str, Any],
    reward_config: Mapping[str, Any],
    seed: int = 0,
    render_mode: str | None = None,
    engine_core: int | None = None,
    worker_core: int | None = None,
) -> Callable[[], Any]:
    """Return a picklable factory that creates one (tuned) :class:`ViZDoomEnv`."""
    return EnvFactory(
        env_config=env_config,
        reward_config=reward_config,
        seed=seed,
        render_mode=render_mode,
        engine_core=engine_core,
        worker_core=worker_core,
    )


def make_vec_env(
    env_config: Mapping[str, Any],
    reward_config: Mapping[str, Any],
    n_envs: int = 1,
    seed: int = 0,
    subprocess: bool = True,
    render_mode: str | None = None,
    tune: bool = True,
    pin_controller: bool = True,
):
    """Create a SB3-compatible vectorised, monitored environment.

    Each worker gets seed ``seed + rank``.  With ``subprocess=True`` and
    ``n_envs > 1`` a :class:`LightSubprocVecEnv` (spawn start method) runs the
    ViZDoom simulations in parallel.  With ``tune=True`` (default) the Windows
    performance plan from :mod:`doom_rl.sysperf` is applied: power throttling
    is disabled and controller, worker and engine processes are pinned to
    separate CPU cores.  Tuning is a no-op on other platforms.
    """
    from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor

    from .sysperf import (
        optimize_current_process,
        pin_current_process,
        plan_core_assignments,
    )

    n_envs = max(1, int(n_envs))
    use_subproc = bool(subprocess and n_envs > 1)

    if tune:
        plan = plan_core_assignments(n_envs, use_subproc)
        optimize_current_process()
        if pin_controller and plan["controller"] is not None:
            pin_current_process(plan["controller"])
    else:
        plan = {"controller": None, "workers": [None] * n_envs, "engines": [None] * n_envs}

    env_fns = [
        make_env_fn(
            env_config,
            reward_config,
            seed=seed + rank,
            render_mode=render_mode,
            engine_core=plan["engines"][rank],
            worker_core=plan["workers"][rank],
        )
        for rank in range(n_envs)
    ]
    if use_subproc:
        # Imported lazily: requires Stable-Baselines3 in the main process only.
        from .sb3_vec import LightSubprocVecEnv

        venv = LightSubprocVecEnv(env_fns, start_method="spawn")
    else:
        venv = DummyVecEnv(env_fns)
    return VecMonitor(venv, filename=None)
