"""Cache images and extract frozen encoder features in four orientations."""
import argparse, os, numpy as np
from lhcnet.data import lc25000_table, lunghist700_table, cache_images, cache_tiles
from lhcnet.encoder import Encoder

a = argparse.ArgumentParser()
a.add_argument("--lc25000", required=True, help="folder of the LC25000 release (contains lung_aca, lung_n, lung_scc)")
a.add_argument("--lunghist700", help="folder of LungHist700 (images and metadata csv)")
a.add_argument("--manifest", default="splits/split_manifest.csv")
a.add_argument("--work", default="work")
a.add_argument("--tile", type=int, default=768)
a = a.parse_args()
os.makedirs(a.work, exist_ok=True)
enc = Encoder()
m = lc25000_table(a.lc25000, a.manifest)
cache_images(list(m.path), f"{a.work}/lc.npy")
np.save(f"{a.work}/lc_feat.npy", enc(np.load(f"{a.work}/lc.npy", mmap_mode="r")))
if a.lunghist700:
    e = lunghist700_table(a.lunghist700)
    e.drop(columns=["path"]).to_csv(f"{a.work}/external.csv", index=False)
    n = cache_tiles(list(e.path), f"{a.work}/ext.npy", a.tile)
    np.save(f"{a.work}/ext_feat.npy", enc(np.load(f"{a.work}/ext.npy", mmap_mode="r")))
    open(f"{a.work}/tiles_per_image.txt", "w").write(str(n))
print("features written to", a.work)
