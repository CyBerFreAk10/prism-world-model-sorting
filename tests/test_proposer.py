"""Proposer checks (need a trained checkpoint; skipped otherwise):  pytest -q tests/test_proposer.py"""
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch
import yaml

CKPT = yaml.safe_load(open("configs/proposer.yaml"))["ckpt"]
pytestmark = pytest.mark.skipif(not (Path(CKPT) / "policy").exists() or not torch.cuda.is_available(),
                                reason="no trained ACT checkpoint / GPU")


@pytest.fixture(scope="module")
def prop():
    from prism.proposer.act_proposer import ACTProposer
    return ACTProposer(CKPT)


@pytest.fixture(scope="module")
def obs():
    with h5py.File("data/expert/ep_0000.h5") as f:
        return {"image": f["obs/image"][60], "joint_pos": f["obs/joint_pos"][60], "gripper": float(f["obs/gripper"][60])}


def test_injector_is_noop_at_z0(prop, obs):
    """Candidate 0 (z=0 through the hook) == LeRobot's own z=0 inference (hook disabled)."""
    from prism.proposer.act_data import to_float_image
    from prism.proposer.act_model import IMG_KEY, STATE_KEY
    c0 = prop.propose(obs, 1, np.random.default_rng(0), noise_std=0.0).actions[0]
    img = torch.from_numpy(obs["image"]).permute(2, 0, 1)[None].cuda()
    st = torch.tensor(np.r_[obs["joint_pos"], obs["gripper"]], dtype=torch.float32).cuda()[None]
    batch = {IMG_KEY: to_float_image(img), STATE_KEY: (st - prop.s_mean) / prop.s_std}
    assert prop.injector.z is None
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        raw = prop.policy.predict_action_chunk(batch).float().cpu().numpy()[0]
    np.testing.assert_allclose(c0, raw * prop.a_std + prop.a_mean, atol=1e-5)


def test_candidate0_unaffected_by_noise_and_n(prop, obs):
    a = prop.propose(obs, 1, np.random.default_rng(0), noise_std=0.0).actions[0]
    b = prop.propose(obs, 32, np.random.default_rng(5), noise_std=0.6).actions[0]
    np.testing.assert_allclose(a, b, atol=2e-3)   # bf16 batch-size effects only


def test_shapes_and_diversity(prop, obs):
    c = prop.propose(obs, 32, np.random.default_rng(1), noise_std=0.6)
    assert c.actions.shape == (32, prop.chunk_size, 6)
    assert np.std(c.actions[1:, -1], axis=0).max() > 0.01
