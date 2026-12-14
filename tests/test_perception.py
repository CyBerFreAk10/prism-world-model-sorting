"""Perception checks:  pytest -q tests/test_perception.py"""
import inspect

import numpy as np
import pytest
import yaml

from prism.env import SortingEnv
from prism.perception.state import STATE_NAMES, Perception

COLOURS = ["red", "green", "blue"]


@pytest.fixture(scope="module")
def setup():
    env = SortingEnv()
    P = Perception(yaml.safe_load(open("configs/env.yaml")), yaml.safe_load(open("configs/perception.yaml")))
    yield env, P
    env.close()


def _perceive(env, P):
    P.reset()
    P.set_calibration(env.scene.base_offset)
    obs = env._obs()
    return P.update(obs["image"], obs["joint_pos"], obs["gripper"])


def test_update_takes_observation_only():
    """The perception API cannot receive ground truth: only image, joints, gripper."""
    assert list(inspect.signature(Perception.update).parameters) == ["self", "image", "joint_pos", "gripper"]


def test_state_vector_layout(setup):
    env, P = setup
    env.reset(0, "standard")
    v = _perceive(env, P).vector()
    assert v.shape == (28,) and len(STATE_NAMES) == 28


@pytest.mark.parametrize("mode", ["standard", "layout", "lighting", "texture", "base", "combined"])
def test_static_accuracy_and_bin_order(setup, mode):
    env, P = setup
    for seed in range(4):
        env.reset(seed, {"mode": mode, "difficulty": "easy"})
        st = _perceive(env, P)
        gt = env.ground_truth()
        for c in COLOURS:
            assert st.cubes[c].visible
            assert np.linalg.norm(st.cubes[c].pos[:2] - gt.cube_pos[c][:2]) < 0.004
            assert np.linalg.norm(st.bins[c].xy - gt.bin_xy[c]) < 0.005
        est = sorted(COLOURS, key=lambda c: -st.bins[c].xy[1])
        assert est == sorted(COLOURS, key=lambda c: -gt.bin_xy[c][1])


def test_cube_touching_same_colour_bin_does_not_merge(setup):
    env, P = setup
    env.reset(7, "standard")
    c = "green"
    b = np.asarray(env.scene.bin_xy[c])
    env.scene.cube_xy[c] = (b + np.array([-(0.038 + 0.015), 0.0])).tolist()   # face touching the wall
    env.scene.cube_yaw[c] = 0.0
    env.apply_scene(env.scene)
    st = _perceive(env, P)
    gt = env.ground_truth()
    assert np.linalg.norm(st.cubes[c].pos[:2] - gt.cube_pos[c][:2]) < 0.004
    assert np.linalg.norm(st.bins[c].xy - b) < 0.004


def test_held_flag_through_grasp_and_release(setup):
    env, P = setup
    env.reset(0, "standard")
    P.reset()
    P.set_calibration(env.scene.base_offset)
    c = "green"
    sol = env.reach.solve_grasp(env.scene.cube_xy[c], env.scene.cube_yaw[c])
    g_open, g_closed = env.cfg["robot"]["grip_open"], env.cfg["robot"]["grip_closed"]
    held_seen, st = [], None

    def move(q5, g, n):
        nonlocal st
        start = env.data.ctrl.copy()
        for i in range(n):
            a = (i + 1) / n
            obs, info = env.step(np.concatenate([(1 - a) * start[:5] + a * q5, [(1 - a) * start[5] + a * g]]))
            st = P.update(obs["image"], obs["joint_pos"], obs["gripper"])
            held_seen.append((st.cubes[c].held, info["gt"].held[c]))

    move(sol.q_pre, g_open, 30)
    move(sol.q_grasp, g_open, 15)
    move(sol.q_grasp, g_closed, 10)
    move(sol.q_pre, g_closed, 20)
    assert st.cubes[c].held and env.ground_truth().held[c]
    assert np.linalg.norm(st.cubes[c].pos - env.ground_truth().cube_pos[c]) < 0.005
    move(sol.q_pre, g_open, 10)                  # release: cube drops back down
    for _ in range(10):
        obs, _ = env.step(env.data.ctrl.copy())
        st = P.update(obs["image"], obs["joint_pos"], obs["gripper"])
    assert not st.cubes[c].held
    agree = np.mean([p == g for p, g in held_seen])
    assert agree > 0.9, f"held flag agrees with GT on only {agree:.0%} of steps"
