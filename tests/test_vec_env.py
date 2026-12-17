"""Tests for the lightweight vectorised environment and CPU pinning plan."""

import numpy as np

from doom_rl.sysperf import plan_core_assignments


def test_core_plan_subprocess_uses_disjoint_cores():
    plan = plan_core_assignments(4, subprocess=True, cpus=list(range(16)))
    assert plan["controller"] == 0
    assert plan["workers"] == [1, 3, 5, 7]
    assert plan["engines"] == [2, 4, 6, 8]
    assert not (set(plan["workers"]) & set(plan["engines"]))
    assert plan["controller"] not in plan["workers"] + plan["engines"]


def test_core_plan_in_process_avoids_cpu_zero_for_engine():
    plan = plan_core_assignments(1, subprocess=False, cpus=list(range(16)))
    assert plan["controller"] == 2
    assert plan["engines"] == [1]
    assert plan["workers"] == [None]
    plan4 = plan_core_assignments(4, subprocess=False, cpus=list(range(16)))
    assert 0 not in plan4["engines"]
    assert len(set(plan4["engines"])) == 4


def test_core_plan_small_machine_is_empty():
    assert plan_core_assignments(2, True, cpus=[0, 1]) == {
        "controller": None,
        "workers": [None, None],
        "engines": [None, None],
    }


def test_core_plan_respects_cpu_offset(monkeypatch):
    monkeypatch.setenv("DOOM_RL_CPU_OFFSET", "5")
    plan = plan_core_assignments(2, subprocess=True, cpus=list(range(16)))
    assert plan["controller"] == 5
    assert plan["workers"] == [6, 8]
    assert plan["engines"] == [7, 9]


def test_light_subproc_vec_env_steps_and_reports_episode_summary():
    from doom_rl.vec_env import make_vec_env

    venv = make_vec_env(
        {"scenario": "defend_the_center"},
        {"mode": "shaped"},
        n_envs=2,
        seed=5,
        subprocess=True,
        tune=False,
    )
    try:
        obs = venv.reset()
        assert obs.shape == (2, 1, 84, 84)  # single grayscale frame by default
        assert obs.dtype == np.uint8
        finished = 0
        for i in range(600):
            actions = np.array([i % 3, (i + 1) % 3], dtype=np.int64)
            obs, rewards, dones, infos = venv.step(actions)
            assert obs.shape == (2, 1, 84, 84)
            assert rewards.shape == (2,)
            for done, info in zip(dones, infos):
                if done:
                    finished += 1
                    assert "episode" in info and "episode_summary" in info
                    summary = info["episode_summary"]
                    assert {"reward", "kills", "accuracy", "steps", "end_reason"} <= set(summary)
            if finished >= 2:
                break
        assert finished >= 2, "expected both environments to finish at least one episode"
    finally:
        venv.close()


def test_light_subproc_vec_env_get_attr_and_env_method():
    from doom_rl.vec_env import make_vec_env

    venv = make_vec_env(
        {"scenario": "defend_the_center"},
        {"mode": "shaped"},
        n_envs=2,
        seed=1,
        subprocess=True,
        tune=False,
    )
    try:
        venv.reset()
        names = venv.env_method("reset")
        assert len(names) == 2 and all(isinstance(item, tuple) for item in names)
        spaces = venv.get_attr("action_space")
        assert all(space.n == 3 for space in spaces)  # defend_the_center default: single-button actions
        from gymnasium.wrappers import RecordEpisodeStatistics

        assert venv.env_is_wrapped(RecordEpisodeStatistics) == [False, False]
    finally:
        venv.close()
