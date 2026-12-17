"""Integration tests for ViZDoomEnv (needs the installed ViZDoom package)."""

import numpy as np
import pytest

from doom_rl.env import STATE_FEATURE_NAMES, ViZDoomEnv, resolve_action_set


def run_episode(env, seed_actions=0, max_steps=2000):
    rng = np.random.default_rng(seed_actions)
    obs, info = env.reset()
    assert "game_vars" in info
    total = 0.0
    for _ in range(max_steps):
        obs, reward, terminated, truncated, info = env.step(int(rng.integers(env.action_space.n)))
        total += reward
        assert env.observation_space.contains(obs)
        if terminated or truncated:
            assert "episode_summary" in info
            return obs, total, terminated, truncated, info
    raise AssertionError("Episode did not finish within max_steps")


@pytest.mark.parametrize("scenario", ["defend_the_center", "deadly_corridor", "health_gathering"])
def test_pixels_env_runs_full_episode(scenario):
    env = ViZDoomEnv(
        env_config={"scenario": scenario, "obs_mode": "pixels", "frame_stack": 4, "img_size": 84},
        reward_config={"mode": "shaped"},
        seed=3,
    )
    try:
        assert env.observation_space.shape == (4, 84, 84)
        assert env.observation_space.dtype == np.uint8
        _, action_defs = resolve_action_set(scenario, "default")
        assert env.action_space.n == len(action_defs) == len(env.action_names)
        obs, total, terminated, truncated, info = run_episode(env)
        assert terminated or truncated
        summary = info["episode_summary"]
        assert summary["steps"] >= 1
        assert summary["reward"] == pytest.approx(total, abs=1e-6)
        assert summary["end_reason"] in ("death", "timeout", "objective")
        assert "reward_components" in summary
        # After a finished episode, reset must start a fresh one.
        obs2, info2 = env.reset()
        assert env.observation_space.contains(obs2)
        assert info2["game_vars"]["KILLCOUNT"] == 0.0
    finally:
        env.close()


def test_observation_matches_frame_processing():
    env = ViZDoomEnv(env_config={"scenario": "defend_the_center", "frame_stack": 3}, seed=5)
    try:
        obs, _ = env.reset()
        # All stacked frames are initialised with the first frame.
        assert np.array_equal(obs[0], obs[1]) and np.array_equal(obs[1], obs[2])
        obs2, *_ = env.step(0)
        # Oldest frame is shifted out; the two newest previous frames remain.
        assert np.array_equal(obs2[0], obs[1])
        assert np.array_equal(obs2[1], obs[2])
        assert obs2.shape == (3, 84, 84)
    finally:
        env.close()


def test_native_and_shaped_rewards_differ_but_share_dynamics():
    cfg = {"scenario": "defend_the_center", "frame_skip": 4}
    env_shaped = ViZDoomEnv(env_config=cfg, reward_config={"mode": "shaped"}, seed=11)
    env_native = ViZDoomEnv(env_config=cfg, reward_config={"mode": "native"}, seed=11)
    try:
        obs_s, _ = env_shaped.reset(seed=11)
        obs_n, _ = env_native.reset(seed=11)
        assert np.array_equal(obs_s, obs_n)
        attack = env_shaped.action_names.index("attack")
        assert env_native.action_names[attack] == "attack"
        rewards_native, rewards_shaped = [], []
        for _ in range(40):
            obs_s, r_s, t_s, tr_s, info_s = env_shaped.step(attack)  # keep firing
            obs_n, r_n, t_n, tr_n, info_n = env_native.step(attack)
            assert np.array_equal(obs_s, obs_n)
            assert info_s["game_vars"] == info_n["game_vars"]
            rewards_native.append(r_n)
            rewards_shaped.append(r_s)
            if t_s or tr_s or t_n or tr_n:
                break
        # Shaped reward includes an ammo cost; native reward only changes on kills/death.
        assert sum(rewards_shaped) != pytest.approx(sum(rewards_native))
    finally:
        env_shaped.close()
        env_native.close()


def test_rgb_crop_rectangular_observation():
    import cv2

    env = ViZDoomEnv(
        env_config={
            "scenario": "defend_the_center",
            "obs_mode": "pixels",
            "frame_stack": 1,
            "img_size": [100, 156],
            "obs_color": "rgb",
            "crop_top": 40,
            "crop_sides": 4,
        },
        reward_config={"mode": "shaped"},
        render_mode="rgb_array",
        seed=4,
        engine_core=None,
    )
    try:
        obs, _ = env.reset()
        assert obs.shape == (3, 100, 156)
        assert obs.dtype == np.uint8
        frame = env.render()
        assert frame is not None and frame.shape == (240, 320, 3)
        expected = cv2.resize(frame[40:, 4:-4], (156, 100), interpolation=cv2.INTER_AREA)
        expected = np.ascontiguousarray(expected.transpose(2, 0, 1))
        assert np.array_equal(obs, expected)
        # Default defend_the_center action set: one button per step.
        assert env.action_names == ["turn_left", "turn_right", "attack"]
        assert env.action_space.n == 3
    finally:
        env.close()


def test_defend_combos_action_set_still_available():
    env = ViZDoomEnv(
        env_config={"scenario": "defend_the_center", "action_set": "combos"},
        reward_config={"mode": "shaped"},
        seed=1,
    )
    try:
        assert env.action_space.n == 6
        assert "turn_left_attack" in env.action_names
    finally:
        env.close()


def test_state_observation_mode():
    env = ViZDoomEnv(
        env_config={"scenario": "defend_the_center", "obs_mode": "state", "frame_stack": 1},
        reward_config={"mode": "shaped"},
        seed=2,
    )
    try:
        obs, _ = env.reset()
        assert obs.shape == (len(STATE_FEATURE_NAMES),)
        assert obs.dtype == np.float32
        assert np.all(obs >= -1.0) and np.all(obs <= 1.0)
        for _ in range(10):
            obs, *_ = env.step(1)
            assert env.observation_space.contains(obs)
    finally:
        env.close()


def test_determinism_with_same_seed():
    cfg = {"scenario": "defend_the_center"}
    r1 = ViZDoomEnv(env_config=cfg, reward_config={"mode": "shaped"}, seed=123)
    r2 = ViZDoomEnv(env_config=cfg, reward_config={"mode": "shaped"}, seed=123)
    try:
        o1, _ = r1.reset()
        o2, _ = r2.reset()
        assert np.array_equal(o1, o2)
        rng = np.random.default_rng(0)
        actions = rng.integers(0, r1.action_space.n, size=30)
        for a in actions:
            o1, rew1, t1, tr1, i1 = r1.step(int(a))
            o2, rew2, t2, tr2, i2 = r2.step(int(a))
            assert np.array_equal(o1, o2)
            assert rew1 == pytest.approx(rew2)
            assert (t1, tr1) == (t2, tr2)
            if t1 or tr1:
                break
    finally:
        r1.close()
        r2.close()


def test_gymnasium_env_checker():
    from stable_baselines3.common.env_checker import check_env

    env = ViZDoomEnv(env_config={"scenario": "defend_the_center"}, reward_config={"mode": "shaped"}, seed=7)
    try:
        check_env(env, warn=True, skip_render_check=True)
    finally:
        env.close()
