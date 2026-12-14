"""Expert checks:  pytest -q tests/test_expert.py"""
import numpy as np
import pytest
import yaml

from prism.env import SortingEnv
from prism.expert.scene_reader import read_scene


@pytest.fixture(scope="module")
def env():
    e = SortingEnv(render_images=False)
    yield e
    e.close()


def _bin_mats(m, body_name):
    bid = m.body(body_name).id
    return sorted({int(m.geom_matid[g]) for g in range(m.ngeom) if m.geom_bodyid[g] == bid})


def test_expert_reads_bin_colour_not_name(env):
    """Swap the materials of bin_red and bin_blue: the red cube must now map to the
    body *named* bin_blue (because it is the one that looks red)."""
    env.reset(seed=0, randomisation_cfg="standard")
    m = env.model
    red_mats, blue_mats = _bin_mats(m, "bin_red"), _bin_mats(m, "bin_blue")
    saved = m.mat_rgba.copy()
    try:
        for a, b in zip(red_mats, blue_mats):
            m.mat_rgba[a], m.mat_rgba[b] = saved[b].copy(), saved[a].copy()
        view = read_scene(m, env.data)
        red_cube = next(c for c in view.cubes if c.body_id == env.cube_body["red"])
        assert np.allclose(red_cube.target_bin_xy, m.body_pos[m.body("bin_blue").id][:2])
        blue_cube = next(c for c in view.cubes if c.body_id == env.cube_body["blue"])
        assert np.allclose(blue_cube.target_bin_xy, m.body_pos[m.body("bin_red").id][:2])
    finally:
        m.mat_rgba[:] = saved


def test_inferred_order_matches_gt_under_layout_shuffle(env):
    for seed in range(8):
        env.reset(seed=seed, randomisation_cfg="layout")
        view = read_scene(env.model, env.data)
        gt = sorted(env.scene.bin_xy, key=lambda c: -env.scene.bin_xy[c][1])
        assert view.bin_order_left_to_right() == gt


def test_clean_episode_succeeds_and_labels_consistent(env):
    from prism.expert.expert import ScriptedExpert
    cfg = yaml.safe_load(open("configs/expert.yaml"))
    env.reset(seed=11, randomisation_cfg="standard")
    rec = ScriptedExpert(env, cfg, np.random.default_rng(0)).run_episode(imperfect=False)
    assert rec.meta["success"]
    T = len(rec)
    assert len(rec.cube_pos) == T + 1 and len(rec.dropped) == T and len(rec.phase) == T
    assert all(rec.in_correct_bin[-1])
    assert not any(rec.dropped)
