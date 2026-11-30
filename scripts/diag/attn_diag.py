"""Cross-attention diagnostic for a timestep verifier: where do step tokens look in the 109 scene keys?

Part 1: attention mass per key group (agents 0-31, static 32-36, lanes 37-106, route 107, ego 108), per layer and
head, over the validation split; also normalised per valid token (1.0 = uniform), and split by step label
(colliding / TTC-failing steps vs the rest).
Part 2: causal check without retraining: hide key groups at inference and re-run train.evaluate.
"""
import argparse, json, sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from diffusion_planner.scorer.dataset import LabelDataset, find_samples, split_by_scenario
from diffusion_planner.scorer.model import Verifier
from diffusion_planner.scorer import train as T

GROUPS = {"agents": (0, 32), "static": (32, 37), "lanes": (37, 107), "route": (107, 108), "ego": (108, 109)}

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--data", required=True)
ap.add_argument("--sidecar", nargs="+", required=True)
ap.add_argument("--max-batches", type=int, default=0)
ap.add_argument("--out", required=True)
a = ap.parse_args()
dev = "cuda"

model = Verifier.load(a.ckpt, "checkpoints/args.json", device=dev)
files = find_samples(a.data)
_, val = split_by_scenario(files, 0.1, 0)
sidecars = [Path(s).expanduser() for s in a.sidecar]
val = [f for f in val if all((s / f.parent.name / f.name).exists() for s in sidecars)]
loader = DataLoader(LabelDataset(val, sidecars), batch_size=32, shuffle=False, num_workers=8)
print(f"{len(val)} validation samples", flush=True)

# --- Part 1: capture attention weights -------------------------------------------------------------------------
store = []
def patch(mha):
    orig = mha.forward
    def fwd(q, k, v, **kw):
        kw["need_weights"], kw["average_attn_weights"] = True, False
        out, w = orig(q, k, v, **kw)
        store.append(w)                                                      # [B*K, heads, T, N]
        return out, None
    mha.forward = fwd
    return orig
origs = [patch(layer.multihead_attn) for layer in model.layers]

L, H = len(model.layers), model.layers[0].multihead_attn.num_heads
names = list(GROUPS)
mass = torch.zeros(L, H, len(names), dtype=torch.float64)                  # summed attention mass
mass_coll = torch.zeros(L, len(names), dtype=torch.float64); n_coll = 0
mass_ttc = torch.zeros(L, len(names), dtype=torch.float64); n_ttc = 0
mass_ok = torch.zeros(L, len(names), dtype=torch.float64); n_ok = 0
valid_count = torch.zeros(len(names), dtype=torch.float64)                 # summed number of valid keys per group
n_rows = 0
entropy = torch.zeros(L, H, dtype=torch.float64)
with torch.no_grad():
    for i, batch in enumerate(loader):
        if a.max_batches and i >= a.max_batches:
            break
        batch = T.to_device(batch, dev)
        store.clear()
        model(batch["inputs"], batch["candidates"], return_aux=True)
        B, K = batch["candidates"].shape[:2]
        _, mask = model.encode(batch["inputs"])                              # [B, 109] True = padding
        valid = (~mask).double().cpu()
        for g, n in enumerate(names):
            s, e = GROUPS[n]
            valid_count[g] += valid[:, s:e].sum(1).sum() * K
        tgt = T.step_targets(batch)
        coll = (tgt["target"][..., 0] > 0) & (tgt["mask"][..., 0] > 0)        # [B, K, T]
        ttc = (tgt["target"][..., 3] > 0) & (tgt["mask"][..., 3] > 0)
        ok = (tgt["target"][..., :4].sum(-1) == 0) & (tgt["mask"][..., 0] > 0)
        coll, ttc, ok = (m.flatten(0, 1).cpu() for m in (coll, ttc, ok))         # [B*K, T]
        for l, w in enumerate(store):
            w = w.double().cpu()                                                # [B*K, H, T, N]
            g_mass = torch.stack([w[..., s:e].sum(-1) for s, e in GROUPS.values()], -1)  # [B*K, H, T, G]
            mass[l] += g_mass.sum((0, 2))
            entropy[l] += (-(w.clamp_min(1e-12)).log().mul(w).sum(-1)).sum((0, 2))
            hm = g_mass.mean(1)                                              # [B*K, T, G] head-averaged
            mass_coll[l] += hm[coll].sum(0); mass_ttc[l] += hm[ttc].sum(0); mass_ok[l] += hm[ok].sum(0)
        n_coll += int(coll.sum()); n_ttc += int(ttc.sum()); n_ok += int(ok.sum())
        n_rows += B * K * store[0].shape[2]
        if i % 50 == 0:
            print(f"batch {i}", flush=True)

frac = mass / n_rows                                                         # [L, H, G], rows sum to 1
avg_valid = valid_count / (n_rows / store[0].shape[2])                     # mean valid keys per group
total_valid = avg_valid.sum()
uniform = avg_valid / total_valid
res = {"n_rows": n_rows, "avg_valid_keys": dict(zip(names, avg_valid.tolist())),
       "uniform_share": dict(zip(names, uniform.tolist())),
       "share_per_layer_head": {f"L{l}H{h}": dict(zip(names, frac[l, h].tolist())) for l in range(L) for h in range(H)},
       "share_per_layer": {f"L{l}": dict(zip(names, frac[l].mean(0).tolist())) for l in range(L)},
       "entropy_nats_per_layer_head": entropy.div(n_rows).tolist(), "log_uniform_nats": float(np.log(total_valid)),
       "share_at_colliding_steps": {f"L{l}": dict(zip(names, (mass_coll[l] / max(n_coll, 1)).tolist())) for l in range(L)},
       "share_at_ttc_fail_steps": {f"L{l}": dict(zip(names, (mass_ttc[l] / max(n_ttc, 1)).tolist())) for l in range(L)},
       "share_at_clean_steps": {f"L{l}": dict(zip(names, (mass_ok[l] / max(n_ok, 1)).tolist())) for l in range(L)},
       "n_steps": {"colliding": n_coll, "ttc_fail": n_ttc, "clean": n_ok}}

# --- Part 2: hide key groups at inference --------------------------------------------------------------------
for layer, o in zip(model.layers, origs):
    layer.multihead_attn.forward = o
enc = model.encode
def hidden(groups):
    def f(inputs, encoding=None):
        memory, mask = enc(inputs, encoding)
        mask = mask.clone()
        for g in groups:
            s, e = GROUPS[g]
            mask[:, s:e] = True
        return memory, mask
    return f
keys = ["all/verifier/regret", "all/verifier/top1", "collision/pair_acc_mixed", "ttc/pair_acc_mixed", "drivable/pair_acc",
        "step/collision/auroc", "step/ttc/auroc", "step/drivable/auroc"]
ablation = {}
for name, groups in [("all", []), ("no_lanes", ["lanes"]), ("no_lanes_static", ["lanes", "static"]),
                     ("no_agents", ["agents"]), ("ego_only", ["agents", "static", "lanes", "route"])]:
    model.encode = hidden(groups)
    m = T.evaluate(model, loader, "cv", dev, progress_mode="ep_cv", step=True,
                   step_metrics=("collision", "ttc"), step_pos_weight=(9.8, 5.3, 10.8, 6.2))
    ablation[name] = {k: m.get(k) for k in keys}
    print(name, json.dumps(ablation[name]), flush=True)
model.encode = enc
res["inference_masking"] = ablation
Path(a.out).write_text(json.dumps(res, indent=1))
print("wrote", a.out)
