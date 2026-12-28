"""heuristics.py — baseline non-RL (rate-based, buffer-based) di atas ladder nominal MPD."""
import numpy as np

from . import config as cfg


def rate_based_policy(obs, env):
    est = env._est_mbps() * cfg.RATE_BASED_FACTOR
    idx = 0
    for i, b in enumerate(env.ladder):
        if b <= est:
            idx = i
    return idx


def buffer_based_policy(obs, env):
    b = env.buffer
    if b <= cfg.BBA_RESERVOIR:
        return 0
    if b >= cfg.BBA_RESERVOIR + cfg.BBA_CUSHION:
        return cfg.NUM_ACTIONS - 1
    return int(np.floor((b - cfg.BBA_RESERVOIR) / cfg.BBA_CUSHION * (cfg.NUM_ACTIONS - 1)))


HEURISTIC_POLICIES = {"rate": rate_based_policy, "buffer": buffer_based_policy}
