"""Proposer interface shared by ACT and any fallback proposer.

propose(obs, n, rng) returns n candidate action chunks. Candidate 0 is ALWAYS the
proposer's deterministic/nominal output (for ACT: z = 0). The world-model-free
ablation baseline executes candidate 0, so 'ACT alone' and 'ACT + world model'
share the proposer, N and the action budget exactly.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Candidates:
    actions: np.ndarray            # (N, chunk, 6) joint-position targets [rad]
    nominal_index: int = 0
    info: dict = field(default_factory=dict)   # e.g. latent z per candidate, noise scale, latency


class Proposer:
    chunk_size: int
    n_action_steps: int

    def reset(self) -> None:
        pass

    def propose(self, obs: dict, n: int, rng: np.random.Generator) -> Candidates:
        raise NotImplementedError

    def nominal(self, obs: dict) -> np.ndarray:
        return self.propose(obs, 1, np.random.default_rng(0)).actions[0]
