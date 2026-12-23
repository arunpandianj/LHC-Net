"""Train the LHC head on a partition of the split manifest for each seed and save predictions."""
import argparse, json, os, numpy as np, pandas as pd
from lhcnet.head import LHCHead

a = argparse.ArgumentParser()
a.add_argument("--work", default="work")
a.add_argument("--split", default="grouped", help="grouped, random or cv0 ... cv4")
a.add_argument("--config", default="config.json")
a.add_argument("--manifest", default="splits/split_manifest.csv")
a = a.parse_args()
cfg = json.load(open(a.config)); m = pd.read_csv(a.manifest)
F = np.load(f"{a.work}/lc_feat.npy", mmap_mode="r"); y = m.y.values
idx = {p: np.where(m[a.split] == p)[0] for p in ("train", "val", "test")}
ext = f"{a.work}/ext_feat.npy"
os.makedirs(f"{a.work}/runs", exist_ok=True)
for seed in cfg["seeds"]:
    h = LHCHead(cfg).fit(F[idx["train"]], y[idx["train"]], F[idx["val"]], y[idx["val"]], seed)
    out = {"test": h.predict_proba(F[idx["test"]]), "val_loss": h.val_loss}
    if a.split == "grouped" and os.path.exists(ext):
        n = int(open(f"{a.work}/tiles_per_image.txt").read())
        out["external"] = h.predict_proba(np.load(ext, mmap_mode="r")).reshape(-1, n, 3).mean(1)
    np.savez(f"{a.work}/runs/{a.split}_s{seed}.npz", **out)
    h.save(f"{a.work}/runs/{a.split}_s{seed}.pt")
    print(f"{a.split} seed {seed}: val loss {h.val_loss:.4f}, epochs {h.epochs}, test accuracy {np.mean(out['test'].argmax(1) == y[idx['test']]):.4f}")
