"""ACT proposer: candidates from the CVAE latent z (+ optional temporally-correlated noise).

Diversity knobs (configs/proposer.yaml):
  z_scale      : z ~ N(0, z_scale^2 I) for candidates 1..N-1. Candidate 0 uses z = 0.
  noise_std    : amplitude of smooth action noise, in units of the per-joint action std
                 (0 = off). The noise is low-pass filtered along the chunk so each
                 candidate is a coherent alternative motion, not jitter (jitter mostly
                 averages out through the position servos).
  noise_smooth : Gaussian smoothing width in steps.
  noise_ramp   : noise grows linearly from 0 at the first step, so candidates start
                 where the robot is and diverge smoothly.
"""
from __future__ import annotations

import time

import numpy as np
import torch

from .act_data import to_float_image
from .act_model import IMG_KEY, STATE_KEY, load_policy
from .base import Candidates, Proposer


def smooth_noise(rng, n, T, D, sigma_steps):
    """(n,T,D) Gaussian noise low-pass filtered along time, rescaled to unit std."""
    if sigma_steps <= 0:
        return rng.standard_normal((n, T, D))
    pad = int(3 * sigma_steps)
    w = np.exp(-0.5 * (np.arange(-pad, pad + 1) / sigma_steps) ** 2)
    w /= w.sum()
    raw = rng.standard_normal((n, T + 2 * pad, D))
    out = np.stack([np.stack([np.convolve(raw[i, :, d], w, mode="valid") for d in range(D)], -1)
                    for i in range(n)])
    return out / (out.std() + 1e-8)


class ACTProposer(Proposer):
    def __init__(self, ckpt_dir, z_scale=1.0, noise_std=0.0, noise_smooth=3.0, noise_ramp=True, device="cuda"):
        self.policy, self.stats, cfg = load_policy(ckpt_dir, device)
        self.injector = self.policy.model.encoder_latent_input_proj
        self.chunk_size = cfg["policy"]["chunk_size"]
        self.n_action_steps = cfg["policy"]["n_action_steps"]
        self.latent_dim = cfg["policy"]["latent_dim"]
        self.dev = torch.device(device)
        self.s_mean = torch.tensor(self.stats["state_mean"], device=self.dev)
        self.s_std = torch.tensor(self.stats["state_std"], device=self.dev)
        self.a_mean = np.array(self.stats["action_mean"], np.float32)
        self.a_std = np.array(self.stats["action_std"], np.float32)
        self.z_scale, self.noise_std, self.noise_smooth, self.noise_ramp = z_scale, noise_std, noise_smooth, noise_ramp

    @torch.no_grad()
    def _infer(self, obs: dict, z: np.ndarray) -> np.ndarray:
        n = len(z)
        img = torch.from_numpy(np.ascontiguousarray(obs["image"])).permute(2, 0, 1)[None].to(self.dev)
        state = torch.tensor(np.concatenate([obs["joint_pos"], [obs["gripper"]]]), dtype=torch.float32,
                             device=self.dev)[None]
        batch = {IMG_KEY: to_float_image(img).expand(n, -1, -1, -1),
                 STATE_KEY: ((state - self.s_mean) / self.s_std).expand(n, -1)}
        self.injector.z = torch.from_numpy(z.astype(np.float32)).to(self.dev)
        try:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                a = self.policy.predict_action_chunk(batch)
        finally:
            self.injector.z = None
        return a.float().cpu().numpy()           # normalised (n, chunk, 6)

    def propose(self, obs, n, rng, z_scale=None, noise_std=None) -> Candidates:
        t0 = time.perf_counter()
        zs = self.z_scale if z_scale is None else z_scale
        ns = self.noise_std if noise_std is None else noise_std
        z = np.zeros((n, self.latent_dim))
        if n > 1:
            z[1:] = zs * rng.standard_normal((n - 1, self.latent_dim))
        a = self._infer(obs, z)
        if ns > 0 and n > 1:
            noise = smooth_noise(rng, n - 1, self.chunk_size, a.shape[-1], self.noise_smooth) * ns
            if self.noise_ramp:
                noise *= np.linspace(0, 1, self.chunk_size)[None, :, None]
            a[1:] += noise
        actions = a * self.a_std + self.a_mean
        return Candidates(actions, 0, {"z": z, "z_scale": zs, "noise_std": ns,
                                       "latency_ms": (time.perf_counter() - t0) * 1000})
