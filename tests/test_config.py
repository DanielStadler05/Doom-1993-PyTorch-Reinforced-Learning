"""Unit tests for configuration loading and validation."""

from pathlib import Path

import pytest

from doom_rl.config import TrainConfig

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "configs"


@pytest.mark.parametrize("path", sorted(CONFIG_DIR.glob("*.yaml")), ids=lambda p: p.name)
def test_shipped_configs_load(path):
    cfg = TrainConfig.from_yaml(path)
    assert cfg.run_name
    assert cfg.ppo.n_envs * cfg.ppo.n_steps % cfg.ppo.batch_size == 0


def test_roundtrip(tmp_path):
    cfg = TrainConfig.from_yaml(CONFIG_DIR / "defend_the_center_shaped.yaml")
    out = tmp_path / "cfg.yaml"
    cfg.to_yaml(out)
    cfg2 = TrainConfig.from_yaml(out)
    assert cfg2.to_dict() == cfg.to_dict()


def test_unknown_keys_are_rejected():
    with pytest.raises(ValueError, match="Unknown top-level"):
        TrainConfig.from_dict({"bogus": 1})
    with pytest.raises(ValueError, match="Unknown key.*env"):
        TrainConfig.from_dict({"env": {"scenario": "defend_the_center", "typo": 1}})
    with pytest.raises(ValueError, match="Unknown key.*ppo"):
        TrainConfig.from_dict({"ppo": {"n_envs": 4, "learning_ratee": 0.1}})


def test_invalid_values_are_rejected():
    with pytest.raises(ValueError):
        TrainConfig.from_dict({"env": {"scenario": "nope"}})
    with pytest.raises(ValueError):
        TrainConfig.from_dict({"env": {"obs_mode": "rgb"}})
    with pytest.raises(ValueError):
        TrainConfig.from_dict({"reward": {"mode": "magic"}})
    with pytest.raises(ValueError):
        TrainConfig.from_dict({"ppo": {"n_envs": 3, "n_steps": 10, "batch_size": 64}})  # 30 % 64 != 0
    with pytest.raises(ValueError):
        TrainConfig.from_dict({"env": {"img_size": 16}})
