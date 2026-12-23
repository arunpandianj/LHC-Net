"""Accuracy with cluster-bootstrap intervals on the test split and the external set."""
import argparse, glob, numpy as np, pandas as pd
from lhcnet.stats import cluster_bootstrap

a = argparse.ArgumentParser()
a.add_argument("--work", default="work")
a.add_argument("--split", default="grouped")
a.add_argument("--manifest", default="splits/split_manifest.csv")
a = a.parse_args()
m = pd.read_csv(a.manifest); te = np.where(m[a.split] == "test")[0]
runs = sorted(glob.glob(f"{a.work}/runs/{a.split}_s*.npz"))
p = np.mean([np.load(r)["test"] for r in runs], 0)
acc, ci = cluster_bootstrap(m.y.values[te], p.argmax(1), m.source.values[te], strata=m.y.values[te])
print(f"{a.split} test, {len(runs)} seeds averaged: accuracy {100*acc:.2f}% (95% CI {100*ci[0]:.2f} to {100*ci[1]:.2f})")
if a.split == "grouped" and "external" in np.load(runs[0]).files:
    e = pd.read_csv(f"{a.work}/external.csv")
    q = np.mean([np.load(r)["external"] for r in runs], 0)
    acc, ci = cluster_bootstrap(e.y.values, q.argmax(1), e.patient_id.values)
    print(f"external, image level: accuracy {100*acc:.2f}% (95% CI {100*ci[0]:.2f} to {100*ci[1]:.2f})")
