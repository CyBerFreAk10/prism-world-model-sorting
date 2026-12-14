"""Fast environment checks:  pytest -q tests/test_env.py"""
import numpy as np
import pytest

from prism.env import SortingEnv
from prism.env.scene import COLOR_NAMES


@pytest.fixture(scope="module")
def env():
    e = SortingEnv()
    yield e
    e.close()


def test_obs_has_no_ground_truth(env):
    obs = env.reset(seed=0, randomisation_cfg="standard")
    assert set(obs) == {"image", "joint_pos", "gripper"}
    assert obs["image"].shape == (224, 224, 3) and obs["image"].dtype == np.uint8
    assert obs["joint_pos"].shape == (5,)
    obs, info = env.step(np.array(env.scene.init_qpos))
    assert set(obs) == {"image", "joint_pos", "gripper"}
    assert "gt" in info  # ground truth lives only in info


def test_reset_deterministic(env):
    o1 = env.reset(seed=42, randomisation_cfg={"mode": "combined", "difficulty": "cluster"})
    s1 = env.scene.to_dict()
    o2 = env.reset(seed=42, randomisation_cfg={"mode": "combined", "difficulty": "cluster"})
    assert env.scene.to_dict() == s1
    assert np.array_equal(o1["image"], o2["image"])


@pytest.mark.parametrize("mode", ["standard", "layout", "lighting", "texture", "base", "combined"])
@pytest.mark.parametrize("difficulty", ["easy", "cluster", "bin_edge", "occluded"])
def test_every_mode_difficulty_is_valid(env, mode, difficulty):
    for seed in range(3):
        env.reset(seed=seed, randomisation_cfg={"mode": mode, "difficulty": difficulty})
        gt = env.ground_truth()
        for c in COLOR_NAMES:  # cubes resting flat on the table, not in a bin
            assert abs(gt.cube_pos[c][2] - 0.015) < 3e-3
            assert gt.in_bin[c] is None
        if difficulty == "cluster":
            assert env.scene.tags["min_cube_separation"] < 0.046
        if difficulty == "occluded":
            v = env.scene.tags["visible_fraction"][env.scene.tags["occluded_cube"]]
            assert 0.3 <= v <= 0.8


def test_snapshot_restore_is_exact(env):
    env.reset(seed=5, randomisation_cfg="combined")
    rng = np.random.default_rng(0)
    for _ in range(5):
        env.step(np.array(env.scene.init_qpos) + rng.normal(0, 0.05, 6))
    snap = env.snapshot()
    acts = [np.array(env.scene.init_qpos) + rng.normal(0, 0.05, 6) for _ in range(10)]
    for a in acts:
        o1, _ = env.step(a)
    env.restore(snap)
    for a in acts:
        o2, _ = env.step(a)
    assert np.allclose(o1["joint_pos"], o2["joint_pos"])
    assert np.array_equal(o1["image"], o2["image"])


def test_contact_grasp_lifts_cube(env):
    """Real contact grasp (no weld assist): IK top-down, close, lift."""
    env.reset(seed=0, randomisation_cfg="standard")
    c = "green"
    sol = env.reach.solve_grasp(env.scene.cube_xy[c], env.scene.cube_yaw[c])
    assert sol is not None
    g_open, g_closed = env.cfg["robot"]["grip_open"], env.cfg["robot"]["grip_closed"]

    def move(q5, g, n):
        start = env.data.ctrl.copy()
        for i in range(n):
            a = (i + 1) / n
            env.step(np.concatenate([(1 - a) * start[:5] + a * q5, [(1 - a) * start[5] + a * g]]))

    move(sol.q_pre, g_open, 30)
    move(sol.q_grasp, g_open, 15)
    move(sol.q_grasp, g_closed, 10)
    move(sol.q_pre, g_closed, 20)
    gt = env.ground_truth()
    assert gt.cube_pos[c][2] > 0.04, f"cube not lifted: z={gt.cube_pos[c][2]:.3f}"
    assert gt.held[c]
