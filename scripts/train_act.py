"""Train ACT (LeRobot ACTPolicy) on raw HDF5 renders of the expert train split.

    python scripts/train_act.py [--config configs/act.yaml] [--kl-weight 2] [--out checkpoints/act_kl2]
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from prism.proposer.act_data import ACTEpisodeDataset, augment, compute_stats, episode_files, to_float_image  # noqa: E402
from prism.proposer.act_model import IMG_KEY, STATE_KEY, make_config  # noqa: E402


def batch_to_policy(b, dev):
    return {IMG_KEY: to_float_image(b["image"].to(dev, non_blocking=True)),
            STATE_KEY: b["state"].to(dev), "action": b["action"].to(dev),
            "action_is_pad": b["action_is_pad"].to(dev)}


@torch.no_grad()
def validate(policy, loader, dev, max_batches=60):
    """Val L1 at z = 0 (eval mode = no VAE encoder): exactly what inference sees."""
    policy.eval()
    tot, n = 0.0, 0
    for i, b in enumerate(loader):
        if i >= max_batches:
            break
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, _ = policy.forward(batch_to_policy(b, dev))
        tot += float(loss)
        n += 1
    policy.train()
    return tot / max(n, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/act.yaml")
    ap.add_argument("--kl-weight", type=float, default=None)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--resume", action="store_true", help="continue from <out>/last.pt (written every val_every steps)")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    if args.kl_weight is not None:
        cfg["policy"]["kl_weight"] = args.kl_weight
    if args.steps is not None:
        cfg["train"]["steps"] = args.steps
    out = Path(args.out or cfg["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    tc = cfg["train"]
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    dev = torch.device("cuda")

    from lerobot.policies.act.modeling_act import ACTPolicy
    train_files = episode_files(cfg["data"]["root"], "train")
    val_files = episode_files(cfg["data"]["root"], "val")
    stats = compute_stats(train_files)
    json.dump(stats, open(out / "stats.json", "w"), indent=1)
    chunk = cfg["policy"]["chunk_size"]
    ds_tr = ACTEpisodeDataset(train_files, chunk, stats, cfg["data"]["mask_mistakes"])
    ds_va = ACTEpisodeDataset(val_files, chunk, stats, cfg["data"]["mask_mistakes"])
    g = torch.Generator().manual_seed(cfg["seed"])
    dl_tr = DataLoader(ds_tr, batch_size=tc["batch_size"], shuffle=True, num_workers=tc["num_workers"],
                       drop_last=True, persistent_workers=True, generator=g, pin_memory=True)
    dl_va = DataLoader(ds_va, batch_size=tc["batch_size"], shuffle=True, num_workers=2,
                       generator=torch.Generator().manual_seed(1))
    print(f"train samples {len(ds_tr)} ({len(train_files)} eps), val samples {len(ds_va)} ({len(val_files)} eps)")

    policy = ACTPolicy(make_config(cfg["policy"])).to(dev)
    policy.train()
    params = policy.get_optim_params()
    params[0]["lr"], params[1]["lr"] = tc["lr"], tc["lr_backbone"]
    opt = torch.optim.AdamW(params, weight_decay=tc["weight_decay"])
    base_lrs = [pg["lr"] for pg in opt.param_groups]

    def lr_at(step):  # linear warmup then cosine decay to 10%
        if step < tc["warmup_steps"]:
            return step / tc["warmup_steps"]
        p = (step - tc["warmup_steps"]) / max(1, tc["steps"] - tc["warmup_steps"])
        return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p))

    json.dump(cfg, open(out / "train_config.json", "w"), indent=1)
    torch.cuda.reset_peak_memory_stats()
    log, best = [], np.inf
    aug_gen = torch.Generator().manual_seed(cfg["seed"] + 1)
    step, t0, it = 0, time.time(), iter(dl_tr)
    t_prev = 0.0                       # training time before a resume (minutes)
    if args.resume and (out / "last.pt").exists():
        ck = torch.load(out / "last.pt", map_location=dev, weights_only=False)
        policy.load_state_dict(ck["policy"])
        opt.load_state_dict(ck["opt"])
        step, log, best, t_prev = ck["step"], ck["log"], ck["best"], ck["train_minutes"]
        aug_gen.set_state(ck["aug_gen"])
        torch.set_rng_state(ck["torch_rng"])
        print(f"resumed at step {step} (best val {best:.4f})", flush=True)
        t0 = time.time() - 0.0
    step0 = step
    run_l1 = run_kl = 0.0
    while step < tc["steps"]:
        try:
            b = next(it)
        except StopIteration:
            it = iter(dl_tr)
            b = next(it)
        b["image"] = augment(b["image"].to(dev, non_blocking=True), cfg["augment"], aug_gen)
        for pg, lr0 in zip(opt.param_groups, base_lrs):
            pg["lr"] = lr0 * lr_at(step)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=tc["amp_bf16"]):
            loss, ld = policy.forward(batch_to_policy(b, dev))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), tc["grad_clip"])
        opt.step()
        step += 1
        run_l1 += ld["l1_loss"]
        run_kl += ld.get("kld_loss", 0.0)
        if step % 100 == 0:
            print(f"step {step} l1 {run_l1/100:.4f} kld {run_kl/100:.3f} lr {opt.param_groups[0]['lr']:.2e} "
                  f"{(time.time()-t0)/(step-step0)*1000:.0f} ms/step", flush=True)
            log.append(dict(step=step, l1=run_l1 / 100, kld=run_kl / 100))
            run_l1 = run_kl = 0.0
        if step % tc["val_every"] == 0 or step == tc["steps"]:
            v = validate(policy, dl_va, dev)
            log[-1]["val_l1_z0"] = v
            print(f"  val l1 (z=0) {v:.4f}", flush=True)
            if v < best:
                best = v
                policy.save_pretrained(str(out / "policy"))
            # Full training state so a crash / reboot can resume (--resume).
            torch.save(dict(policy=policy.state_dict(), opt=opt.state_dict(), step=step, log=log, best=best,
                            train_minutes=t_prev + (time.time() - t0) / 60, aug_gen=aug_gen.get_state(),
                            torch_rng=torch.get_rng_state()), out / "last.pt.tmp")
            (out / "last.pt.tmp").replace(out / "last.pt")
    summary = dict(steps=tc["steps"], train_minutes=t_prev + (time.time() - t0) / 60, best_val_l1_z0=best,
                   vram_peak_gib=torch.cuda.max_memory_allocated() / 2**30,
                   final_kld=log[-1]["kld"], kl_weight=cfg["policy"]["kl_weight"])
    json.dump({"summary": summary, "log": log}, open(out / "train_log.json", "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
