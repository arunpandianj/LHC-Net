import os, glob
import numpy as np, pandas as pd, cv2
from concurrent.futures import ThreadPoolExecutor

SIZE = 224
FOLDER = {"lung_aca": 0, "lung_n": 1, "lung_scc": 2}
EXT = (".jpg", ".jpeg", ".png")


def load_rgb(path):
    return cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)


def resize(img):
    return cv2.resize(img, (SIZE, SIZE), interpolation=cv2.INTER_LINEAR)


def lc25000_table(root, manifest):
    """Attach file paths of the LC25000 lung images (original release) to the split manifest."""
    paths = {}
    for folder in FOLDER:
        d = next(iter(glob.glob(os.path.join(root, "**", folder), recursive=True)), None)
        if d is None:
            raise FileNotFoundError(f"folder {folder} not found under {root}")
        for f in os.listdir(d):
            if f.lower().endswith(EXT):
                paths[os.path.splitext(f)[0]] = os.path.join(d, f)
    m = pd.read_csv(manifest)
    m["path"] = m.stem.map(paths)
    if m.path.isna().any():
        raise ValueError(f"{m.path.isna().sum()} manifest entries have no image")
    return m


def lunghist700_table(root):
    """Image table of LungHist700 with three-class labels (subclasses merged)."""
    files = {os.path.splitext(os.path.basename(p))[0]: p for p in glob.glob(os.path.join(root, "**", "*"), recursive=True) if p.lower().endswith(EXT)}
    meta = pd.read_csv(glob.glob(os.path.join(root, "**", "*.csv"), recursive=True)[0])
    meta["name"] = [f"{a}{'' if pd.isna(b) else '_' + str(b)}_{c}_{d}" for a, b, c, d in zip(meta.superclass, meta.subclass, meta.resolution, meta.image_id)]
    meta["path"] = meta.name.map(files)
    meta["y"] = meta.superclass.map({"aca": 0, "nor": 1, "scc": 2, "ssc": 2})
    return meta[meta.path.notna()].reset_index(drop=True)


def tile_boxes(h, w, s):
    """Overlapping square tiles of side s that cover an h x w image."""
    s = min(s, h, w)
    ny, nx = int(np.ceil(h / s)), int(np.ceil(w / s))
    return [(int(y), int(x), s) for y in np.linspace(0, h - s, ny) for x in np.linspace(0, w - s, nx)]


def cache_images(paths, out, workers=8):
    """Resize images to 224 x 224 and store them as a uint8 array."""
    X = np.lib.format.open_memmap(out, "w+", "uint8", (len(paths), SIZE, SIZE, 3))
    def put(i): X[i] = resize(load_rgb(paths[i]))
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(put, range(len(paths))))
    X.flush()
    return out


def cache_tiles(paths, out, tile=768, workers=4):
    """Cut every external image into overlapping tiles and store them resized; returns tiles per image."""
    h, w = load_rgb(paths[0]).shape[:2]
    boxes = tile_boxes(h, w, tile)
    X = np.lib.format.open_memmap(out, "w+", "uint8", (len(paths) * len(boxes), SIZE, SIZE, 3))
    def put(i):
        a = load_rgb(paths[i])
        for j, (y, x, s) in enumerate(tile_boxes(*a.shape[:2], tile)):
            X[i * len(boxes) + j] = resize(a[y:y + s, x:x + s])
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(put, range(len(paths))))
    X.flush()
    return len(boxes)
