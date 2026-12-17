"""Doom RL: PPO + custom reward shaping for ViZDoom.

Keep this module lightweight: worker processes spawned for vectorised
environments import ``doom_rl`` and must not pull in PyTorch or
Stable-Baselines3.
"""

__version__ = "1.0.0"
