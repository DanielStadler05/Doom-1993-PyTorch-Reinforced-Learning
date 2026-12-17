"""Lightweight environment worker for the custom SubprocVecEnv.

This module must stay free of PyTorch / Stable-Baselines3 imports: spawned
worker processes import it, and loading a deep-learning stack in every
worker wastes hundreds of MB of RAM per environment and slows training down.
"""

from __future__ import annotations

from typing import Any, Callable, Mapping

import gymnasium as gym


class EnvFactory:
    """Picklable factory that creates one tuned :class:`ViZDoomEnv` per worker."""

    def __init__(
        self,
        env_config: Mapping[str, Any],
        reward_config: Mapping[str, Any],
        seed: int = 0,
        render_mode: str | None = None,
        engine_core: int | None = None,
        worker_core: int | None = None,
    ) -> None:
        self.env_config = dict(env_config)
        self.reward_config = dict(reward_config)
        self.seed = int(seed)
        self.render_mode = render_mode
        self.engine_core = engine_core
        self.worker_core = worker_core

    def __call__(self):
        try:
            import cv2

            cv2.setNumThreads(1)
        except Exception:  # pragma: no cover - optional tuning
            pass
        if self.engine_core is not None or self.worker_core is not None:
            from .sysperf import optimize_current_process, pin_current_process

            optimize_current_process()
            pin_current_process(self.worker_core)
        from .env import ViZDoomEnv

        return ViZDoomEnv(
            env_config=self.env_config,
            reward_config=self.reward_config,
            render_mode=self.render_mode,
            seed=self.seed,
            engine_core=self.engine_core,
        )


def _is_wrapped(env: Any, wrapper_class: type) -> bool:
    current = env
    while True:
        if isinstance(current, wrapper_class):
            return True
        if isinstance(current, gym.Wrapper) and current is not current.env:
            current = current.env
        else:
            return False


def env_worker(remote, parent_remote, env_fn_wrapper) -> None:
    """Serve env commands over a pipe (same protocol as SB3's SubprocVecEnv)."""
    parent_remote.close()
    env_fn: Callable[[], Any] = getattr(env_fn_wrapper, "var", env_fn_wrapper)
    env = env_fn()
    reset_info: dict[str, Any] = {}
    while True:
        try:
            cmd, data = remote.recv()
            if cmd == "step":
                observation, reward, terminated, truncated, info = env.step(data)
                done = bool(terminated or truncated)
                info["TimeLimit.truncated"] = bool(truncated and not terminated)
                if done:
                    info["terminal_observation"] = observation
                    observation, reset_info = env.reset()
                remote.send((observation, reward, done, info, reset_info))
            elif cmd == "reset":
                seed, options = data if isinstance(data, (tuple, list)) else (data, None)
                try:
                    observation, reset_info = env.reset(seed=seed, options=options)
                except TypeError:
                    observation, reset_info = env.reset(seed=seed)
                remote.send((observation, reset_info))
            elif cmd == "render":
                remote.send(env.render())
            elif cmd == "close":
                try:
                    env.close()
                finally:
                    remote.close()
                break
            elif cmd == "get_spaces":
                remote.send((env.observation_space, env.action_space))
            elif cmd == "env_method":
                method = env.get_wrapper_attr(data[0])
                remote.send(method(*data[1], **data[2]))
            elif cmd == "get_attr":
                remote.send(env.get_wrapper_attr(data))
            elif cmd == "has_attr":
                try:
                    env.get_wrapper_attr(data)
                    remote.send(True)
                except AttributeError:
                    remote.send(False)
            elif cmd == "set_attr":
                setattr(env, data[0], data[1])
                remote.send(None)
            elif cmd == "is_wrapped":
                remote.send(_is_wrapped(env, data))
            else:
                raise NotImplementedError(f"Unknown worker command: {cmd!r}")
        except EOFError:
            break
        except KeyboardInterrupt:
            break
