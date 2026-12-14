"""Generate the expert dataset (HDF5 episodes + index.json + splits.json).

    python scripts/gen_dataset.py                    # uses configs/expert.yaml (150 episodes)
    python scripts/gen_dataset.py --n 12 --out data/tmp --imperfect-prob 1.0   # quick test

Every episode has its own scene seed, so splitting by episode == splitting by
scene config. Splits are stratified by difficulty x imperfect.
"""
import argparse
import json
import multiprocessing as mp
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import yaml  # noqa: E402

MODES = ["standard", "layout", "lighting", "texture", "base", "combined"]


def plan_all(cfg, n, imperfect_prob):
    """Deterministic per-episode (mode, difficulty, imperfect, seed) with EXACT quotas.

    Difficulty counts follow difficulty_weights exactly (largest-remainder rounding),
    modes are balanced within each difficulty, and exactly round(n * imperfect_prob)
    episodes are imperfect, spread across difficulties. Independent random draws
    drifted noticeably at n=150 (e.g. 19 bin_edge vs 30 intended)."""
    ds = cfg["dataset"]
    rng = np.random.default_rng([cfg["seed"], 12345])
    diffs, w = zip(*ds["difficulty_weights"].items())
    w = np.array(w) / sum(w)
    counts = np.floor(w * n).astype(int)
    for k in np.argsort(-(w * n - counts))[: n - counts.sum()]:
        counts[k] += 1
    rows = []
    for d, c in zip(diffs, counts):
        off = int(rng.integers(len(MODES)))            # one random offset per difficulty
        n_imp = int(round(c * imperfect_prob))         # imperfect quota per difficulty
        imp = set(rng.choice(c, size=n_imp, replace=False).tolist())
        rows += [(d, MODES[(j + off) % len(MODES)], j in imp) for j in range(c)]
    rows = [rows[k] for k in rng.permutation(n)]
    return [dict(index=i, seed=ds["seed_offset"] + i, mode=m, difficulty=d, imperfect=bool(imp))
            for i, (d, m, imp) in enumerate(rows)]


def _deep_update(base, over):
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _deep_update(base[k], v)
        else:
            base[k] = v
    return base


def _rand_cfg(cfg):
    """configs/randomisation.yaml + this dataset's `scene_overrides` (if any)."""
    from prism.env.sorting_env import load_yaml
    return _deep_update(load_yaml("configs/randomisation.yaml"), cfg.get("scene_overrides", {}))


def worker(args):
    plan, cfg, out_dir = args
    from prism.data.hdf5_io import write_episode
    from prism.env import SortingEnv
    from prism.expert.expert import ScriptedExpert

    env = SortingEnv(rand_cfg=_rand_cfg(cfg))
    t0 = time.time()
    try:
        env.reset(plan["seed"], {"mode": plan["mode"], "difficulty": plan["difficulty"]})
    except RuntimeError as e:
        return {**plan, "error": str(e)}
    expert = ScriptedExpert(env, cfg, np.random.default_rng([cfg["seed"], plan["index"], 1]))
    rec = expert.run_episode(plan["imperfect"])
    path = Path(out_dir) / f"ep_{plan['index']:04d}.h5"
    write_episode(path, rec, env.scene.to_dict(), extra=plan,
                  compression=cfg["dataset"]["image_compression"], level=cfg["dataset"]["image_compression_level"])
    env.close()
    return {**plan, **rec.meta, "file": path.name, "segments": rec.segments, "gen_seconds": time.time() - t0}


def make_splits(index, fracs, seed):
    """Stratified by (difficulty, imperfect); unit = episode (= unique scene seed)."""
    rng = np.random.default_rng(seed)
    strata = {}
    for e in index:
        if "error" in e:
            continue
        strata.setdefault((e["difficulty"], e["imperfect"]), []).append(e["index"])
    splits = {"train": [], "val": [], "test": []}
    for key in sorted(strata):
        ids = list(rng.permutation(strata[key]))
        n = len(ids)
        n_val = int(round(n * fracs["val"]))
        n_test = int(round(n * fracs["test"]))
        splits["test"] += ids[:n_test]
        splits["val"] += ids[n_test:n_test + n_val]
        splits["train"] += ids[n_test + n_val:]
    splits = {k: sorted(int(i) for i in v) for k, v in splits.items()}
    seeds = {k: {next(e["seed"] for e in index if e["index"] == i) for i in v} for k, v in splits.items()}
    assert not (seeds["train"] & seeds["val"]) and not (seeds["train"] & seeds["test"]) \
        and not (seeds["val"] & seeds["test"]), "scene seeds leak across splits"
    return splits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/expert.yaml")
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--imperfect-prob", type=float, default=None)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    ds = cfg["dataset"]
    n = args.n or ds["n_episodes"]
    out = Path(args.out or ds["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    p_imp = cfg["imperfect"]["episode_prob"] if args.imperfect_prob is None else args.imperfect_prob

    plans = plan_all(cfg, n, p_imp)
    t0 = time.time()
    index = []
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for k, r in enumerate(pool.imap_unordered(worker, [(p, cfg, str(out)) for p in plans])):
            index.append(r)
            tag = "ERR " + r["error"] if "error" in r else \
                f"success={r['success']} steps={r['n_steps']} attempts={r['n_attempts']}"
            print(f"[{k+1}/{n}] ep {r['index']:4d} {r['mode']:9s} {r['difficulty']:9s} "
                  f"imperfect={r['imperfect']!s:5s} {tag}", flush=True)
    index.sort(key=lambda r: r["index"])
    json.dump(index, open(out / "index.json", "w"), indent=1, default=float)
    splits = make_splits(index, ds["splits"], cfg["seed"])
    json.dump({**splits, "unit": "episode (each episode has a unique scene seed)",
               "eval_seed_base": ds["eval_seed_base"],
               "note": "planner/proposer eval uses seeds >= eval_seed_base, never in this dataset"},
              open(out / "splits.json", "w"), indent=1)
    errs = [r for r in index if "error" in r]
    print(f"done in {time.time()-t0:.0f}s; {len(index)-len(errs)} episodes, {len(errs)} scene errors; "
          f"splits: { {k: len(v) for k, v in splits.items()} }")
    print("mistakes injected:", Counter(m for r in index if "mistakes" in r for m in r["mistakes"].values()))


if __name__ == "__main__":
    main()
