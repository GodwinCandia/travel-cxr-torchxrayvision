"""Score one dataset with TorchXRayVision (densenet121-res224-all) and record image properties and duplicates.

    python scripts/01_score_dataset.py pakistan
    python scripts/01_score_dataset.py kaggle  [--keys results/tables/S3_dataset2_per_image_scores.csv]
    python scripts/01_score_dataset.py uganda

Writes to the work folder:
    <dataset>_results.npz   calibrated scores (18 outputs), pooled features, logits, 7x7 class activation maps,
                            16x16 average hashes, output names
    <dataset>_meta.json     per image: file, label, source, width, height, colour difference, mean/sd pixel, bytes
    <dataset>_dups.json     exact duplicate groups (identical files) and near-duplicate pairs (hash distance <= 6)

Dataset layouts (as downloaded):
    pakistan  "TB Chest X-rays/" (label 1) and "Normal Chest X-rays/" (label 0)
    kaggle    "Tuberculosis/" and "Normal/" with Tuberculosis.metadata.xlsx and Normal.metadata.xlsx
              (each image's source is read from the URL column). The study used all TB images, all NLM normal
              images and a random 600 of the RSNA normal images; pass --keys with S3 to score exactly the same set,
              or leave it out to draw the sample afresh (random.seed(2026)).
    uganda    "images/" with metadata.csv (file_name, label: Positive / Negative / Others)
"""
import argparse, collections, csv, glob, hashlib, json, os, random, sys, time
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import paths as P
import npxrv


def items_pakistan(root):
    out = []
    for label, d in [(1, "TB Chest X-rays"), (0, "Normal Chest X-rays")]:
        for f in sorted(os.listdir(os.path.join(root, d))):
            if f.lower().endswith((".png", ".jpg", ".jpeg")):
                out.append({"file": f"{d}/{f}", "label": label, "source": "Pakistan"})
    return out


def items_kaggle(root, keys_csv=None):
    import pandas as pd
    src = {}
    for cls in ["Normal", "Tuberculosis"]:
        x = pd.read_excel(os.path.join(root, f"{cls}.metadata.xlsx"))
        name_col = next(c for c in x.columns if "name" in c.lower())
        url_col = next(c for c in x.columns if "url" in c.lower())
        for n, u in zip(x[name_col], x[url_col]):
            host = str(u).split("/")[2] if "//" in str(u) else str(u)
            src[str(n).replace(".png", "")] = {"www.kaggle.com": "RSNA", "www.ncbi.nlm.nih.gov": "NLM", "tuberculosis.by": "Belarus"}.get(host, host)
    if keys_csv:
        keys = [r["image"] for r in csv.DictReader(open(keys_csv))]
    else:
        tb = [k for k in src if k.startswith("Tuberculosis")]
        nlm = [k for k in src if k.startswith("Normal") and src[k] == "NLM"]
        rsna = sorted(k for k in src if k.startswith("Normal") and src[k] == "RSNA")
        random.seed(2026)
        keys = tb + nlm + random.sample(rsna, 600)
    keys = sorted(keys, key=lambda k: (k.split("-")[0], int(k.split("-")[1])))
    return [{"file": f"{'Normal' if k.startswith('Normal') else 'Tuberculosis'}/{k}.png", "key": k,
             "label": int(k.startswith("Tuberculosis")), "source": src[k]} for k in keys]


def items_uganda(root):
    out = []
    for r in csv.DictReader(open(os.path.join(root, "metadata.csv"))):
        f = r["file_name"]
        series = ("lacuna_1" if "lacuna_1" in f else "lacuna_2" if "lacuna_2" in f
                  else "digital" if f.lower().endswith(".jpg") else "tinted")
        out.append({"file": f, "label": r["label"], "source": series})
    return out


def ahash(im):
    g = np.asarray(im.convert("L").resize((16, 16), Image.BILINEAR), dtype=np.float32)
    return (g > g.mean()).flatten()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=["pakistan", "kaggle", "uganda"])
    ap.add_argument("--keys", help="CSV whose 'image' column lists the exact images to score (kaggle only)")
    a = ap.parse_args()
    root = P.DATA[a.dataset]
    items = {"pakistan": items_pakistan, "uganda": items_uganda}.get(a.dataset, lambda r: items_kaggle(r, a.keys))(root)
    m = npxrv.DenseNet(P.WEIGHTS)
    N = len(items); S = np.zeros((N, 18), np.float32); F = np.zeros((N, 1024), np.float32)
    L = np.zeros((N, 18), np.float32); C = np.zeros((N, 18, 7, 7), np.float16); H = np.zeros((N, 256), bool)
    md5 = collections.defaultdict(list); meta = []
    t0 = time.time()
    for i in range(0, N, 8):
        batch = items[i:i + 8]; xs = []
        for j, it in enumerate(batch):
            p = os.path.join(root, it["file"])
            im = Image.open(p); arr = np.asarray(im)
            rgbd = float(np.abs(arr[..., 0].astype(int) - arr[..., 1].astype(int)).mean()) if arr.ndim == 3 else 0.0
            g = arr if arr.ndim == 2 else arr[..., :3].mean(2)
            H[i + j] = ahash(im); md5[hashlib.md5(open(p, "rb").read()).hexdigest()].append(it["file"])
            xs.append(npxrv.preprocess(p, mode="mean"))
            meta.append({**it, "w": im.width, "h": im.height, "rgb_diff": rgbd, "mean_px": float(g.mean()),
                         "std_px": float(g.std()), "bytes": os.path.getsize(p)})
        f = m.features(np.stack(xs)); pr, pooled, lg = m.head(f)
        S[i:i + len(batch)] = pr; F[i:i + len(batch)] = pooled; L[i:i + len(batch)] = lg; C[i:i + len(batch)] = m.cams(f)
        if (i // 8) % 25 == 0:
            print(f"{i + len(batch)}/{N} {time.time() - t0:.0f}s", flush=True)
    np.savez_compressed(P.work(f"{a.dataset}_results.npz"), scores=S, feats=F, logits=L, cams=C, hashes=H,
                        pathologies=np.array(m.pathologies), files=np.array([x["file"] for x in meta]))
    json.dump(meta, open(P.work(f"{a.dataset}_meta.json"), "w"))
    exact = [v for v in md5.values() if len(v) > 1]
    near = []
    for i in range(N):
        d = (H[i + 1:] != H[i]).sum(1)
        near += [[meta[i]["file"], meta[i + 1 + int(j)]["file"], int(d[j])] for j in np.where(d <= 6)[0]]
    json.dump({"exact": exact, "near": near}, open(P.work(f"{a.dataset}_dups.json"), "w"), indent=1)
    print(f"DONE {N} images in {time.time() - t0:.0f}s; exact duplicate groups {len(exact)}, near pairs {len(near)}")


if __name__ == "__main__":
    main()
