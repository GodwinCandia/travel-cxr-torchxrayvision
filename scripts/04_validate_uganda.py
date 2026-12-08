"""Dataset 3 (Uganda): pre-specified validation at the locked Pakistani thresholds, then the final analyses
(conflicting-label duplicates excluded; exploratory image-series subgroups).
Run after: python scripts/01_score_dataset.py uganda  (and pakistan, kaggle for the cross-dataset duplicate check)"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import paths as P
# Uganda external validation (pre-specified in uganda_validation_plan_locked.json)
import json, numpy as np, collections
from scipy import stats
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict, StratifiedKFold
import hashlib, os

RES = P.RESULTS
U = np.load(P.work("uganda_results.npz"))
meta = json.load(open(P.work("uganda_meta.json")))
plan = json.load(open(f"{RES}/records/uganda_validation_plan_locked.json"))
locked = plan["thresholds"]
paths = [str(p) for p in U["pathologies"]]
TB9 = ["Consolidation", "Infiltration", "Fibrosis", "Pleural_Thickening", "Effusion", "Nodule", "Mass", "Lung Lesion", "Lung Opacity"]
ix = [paths.index(p) for p in TB9]
S = U["scores"].astype(float)
sc_all = {"max18": np.nanmax(S, 1), "max9": S[:, ix].max(1), "mean9": S[:, ix].mean(1)}
lab_all = np.array([m["label"] for m in meta])

# ---- duplicates (exact by file hash; near by 16x16 average hash, Hamming <= 4)
md5 = [hashlib.md5(open(os.path.join(P.DATA["uganda"], m["file"]), "rb").read()).hexdigest() for m in meta]
groups = collections.defaultdict(list)
for i, h in enumerate(md5): groups[h].append(i)
exact = [g for g in groups.values() if len(g) > 1]
drop = set(i for g in exact for i in g[1:])
H = U["hashes"].astype(np.uint8)
near = []
for i in range(len(H)):
    d = (H[i + 1:] != H[i]).sum(1)
    for j in np.where(d <= 4)[0]:
        near.append((i, i + 1 + int(j), int(d[j])))
near = [p for p in near if p[0] not in drop and p[1] not in drop and md5[p[0]] != md5[p[1]]]
_h = [np.load(P.work(f"{d}_results.npz")) for d in ("pakistan", "kaggle")]
D12 = {"h": np.concatenate([z["hashes"] for z in _h]), "keys": np.concatenate([z["files"] for z in _h])}
cross = []
for i in range(len(H)):
    d = (D12["h"] != H[i]).sum(1)
    if d.min() <= 4: cross.append((meta[i]["file"], str(D12["keys"][d.argmin()]), int(d.min())))
mixed_exact = [g for g in exact if len(set(lab_all[g])) > 1]
print("exact dup groups", len(exact), "images dropped", len(drop), "groups with conflicting labels", len(mixed_exact))
print("near-dup pairs", len(near), "cross-dataset near matches", len(cross))

keep = np.array([i not in drop for i in range(len(meta))])
lab = lab_all[keep]; sc = {k: v[keep] for k, v in sc_all.items()}
M = [m for m, k in zip(meta, keep) if k]; C = U["cams"][keep].astype(np.float32)
pn = (lab == "Positive") | (lab == "Negative"); y = (lab[pn] == "Positive").astype(int)
print("analysed", {k: int((lab == k).sum()) for k in ["Positive", "Negative", "Others"]})

rng = np.random.default_rng(7)
def boot_auc(yv, s, B=2000):
    i1, i0 = np.where(yv == 1)[0], np.where(yv == 0)[0]; bs = []
    for _ in range(B):
        i = np.concatenate([rng.choice(i1, len(i1)), rng.choice(i0, len(i0))]); bs.append(roc_auc_score(yv[i], s[i]))
    return [float(roc_auc_score(yv, s)), *[float(x) for x in np.percentile(bs, [2.5, 97.5])]]
def cp(k, n): return [k / n, stats.beta.ppf(.025, k, n - k + 1) if k else 0., stats.beta.ppf(.975, k + 1, n - k) if k < n else 1.]

out = {"n": {"Positive": int((lab == "Positive").sum()), "Negative": int((lab == "Negative").sum()), "Others": int((lab == "Others").sum())},
       "dups": {"exact_groups": len(exact), "dropped": len(drop), "conflicting": len(mixed_exact), "near_pairs": len(near), "cross_dataset": cross}}
prim = {}
for k in ["max18", "max9", "mean9"]:
    s = sc[k][pn]; r = {"auc": boot_auc(y, s)}
    so = sc[k][lab == "Others"]
    for tg, thr in locked[k].items():
        tp = int(((s >= thr) & (y == 1)).sum()); fn = int(((s < thr) & (y == 1)).sum()); tn = int(((s < thr) & (y == 0)).sum()); fp = int(((s >= thr) & (y == 0)).sum())
        r[tg] = {"sens": cp(tp, tp + fn), "spec": cp(tn, tn + fp), "tp": tp, "fn": fn, "tn": tn, "fp": fp, "others_flagged": float((so >= thr).mean())}
    prim[k] = r
    print(k, "AUC %.3f (%.3f-%.3f)" % tuple(r["auc"]), " | ".join(f"{tg}: se {100*r[tg]['sens'][0]:.1f} sp {100*r[tg]['spec'][0]:.1f} oth {100*r[tg]['others_flagged']:.0f}" for tg in ["0.99", "0.95", "0.9"]))
out["primary"] = prim
# Others counted as negative (sensitivity analysis)
y2 = (lab == "Positive").astype(int)
out["others_as_negative_auc"] = {k: float(roc_auc_score(y2, sc[k])) for k in sc}
out["others_vs_negative_auc"] = {k: float(roc_auc_score((lab[lab != "Positive"] == "Others").astype(int), sc[k][lab != "Positive"])) for k in sc}
print("Others as negative AUC", {k: round(v, 3) for k, v in out["others_as_negative_auc"].items()}, "Others vs Negative", {k: round(v, 3) for k, v in out["others_vs_negative_auc"].items()})

# ---- local recalibration 500 splits
def split_spec(s, yv, targets=(0.99, 0.95, 0.90), B=500, seed=11):
    r = np.random.default_rng(seed); res = {t: {"se": [], "sp": []} for t in targets}
    i1, i0 = np.where(yv == 1)[0], np.where(yv == 0)[0]
    for _ in range(B):
        c1 = r.permutation(i1); c0 = r.permutation(i0); k1 = int(.3 * len(i1)); k0 = int(.3 * len(i0))
        for t in targets:
            thr = np.quantile(s[c1[:k1]], 1 - t)
            res[t]["se"].append((s[c1[k1:]] >= thr).mean()); res[t]["sp"].append((s[c0[k0:]] < thr).mean())
    return {str(t): {"se_med": float(np.median(v["se"])), "sp_med": float(np.median(v["sp"])), "sp_ci": [float(x) for x in np.percentile(v["sp"], [2.5, 97.5])],
                     "se_ci": [float(x) for x in np.percentile(v["se"], [2.5, 97.5])], "tpp": float(np.mean((np.array(v["se"]) >= .9) & (np.array(v["sp"]) >= .7)))} for t, v in res.items()}
out["recal"] = {k: split_spec(sc[k][pn], y) for k in sc}
for k, v in out["recal"].items(): print("recal", k, {t: (round(100 * x["se_med"], 1), round(100 * x["sp_med"], 1), round(100 * x["tpp"], 1)) for t, x in v.items()})

# ---- image-property shortcut
X = np.array([[m["mean_px"], m["std_px"], m["w"] / m["h"], np.log(m["bytes"]), m["rgb_diff"], m["w"] * m["h"]] for m in M])[pn]
Xs = (X - X.mean(0)) / (X.std(0) + 1e-9)
cv = StratifiedKFold(5, shuffle=True, random_state=0)
pimg = cross_val_predict(LogisticRegression(max_iter=3000), Xs, y, cv=cv, method="predict_proba")[:, 1]
pboth = cross_val_predict(LogisticRegression(max_iter=3000), np.column_stack([Xs, sc["mean9"][pn]]), y, cv=cv, method="predict_proba")[:, 1]
out["img_auc"] = boot_auc(y, pimg); out["img_mean9_auc"] = boot_auc(y, pboth)
out["img_single"] = {n: float(roc_auc_score(y, X[:, j])) for j, n in enumerate(["mean_px", "std_px", "aspect", "log_bytes", "rgb_diff", "pixels"])}
out["rgb_any"] = {k: float((np.array([m["rgb_diff"] for m in M])[lab == k] > 0.5).mean()) for k in ["Positive", "Negative", "Others"]}
print("image-property AUC", np.round(out["img_auc"], 3), "with mean9", np.round(out["img_mean9_auc"], 3), {k: round(v, 3) for k, v in out["img_single"].items()}, "rgb>0.5", out["rgb_any"])
# propensity matching if shortcut is material
if out["img_auc"][0] > 0.7:
    ps = np.clip(pimg, 1e-6, 1 - 1e-6); lg = np.log(ps / (1 - ps)); cal = 0.2 * lg.std()
    i1, i0 = np.where(y == 1)[0], np.where(y == 0)[0]; pairs = []
    for j in i0:
        d = np.abs(lg[i1] - lg[j]); k = d.argmin()
        if d[k] <= cal: pairs.append((i1[k], j))
    pairs = np.array(pairs)
    def mauc(s):
        a = [roc_auc_score(np.r_[np.ones(len(pairs)), np.zeros(len(pairs))], np.r_[s[pairs[:, 0]], s[pairs[:, 1]]])]
        bs = []
        for _ in range(1000):
            b = pairs[rng.integers(0, len(pairs), len(pairs))]
            bs.append(roc_auc_score(np.r_[np.ones(len(b)), np.zeros(len(b))], np.r_[s[b[:, 0]], s[b[:, 1]]]))
        return [a[0], *[float(x) for x in np.percentile(bs, [2.5, 97.5])]]
    out["matched"] = {"n_pairs": len(pairs), "n_tb_distinct": int(len(set(pairs[:, 0]))), "img": mauc(pimg), **{k: mauc(sc[k][pn]) for k in sc}}
    print("matched", {k: (np.round(v, 3) if isinstance(v, list) else v) for k, v in out["matched"].items()})

# ---- CAM vertical distribution (summed TB-related maps, as for dataset 2)
Cn = C[pn][:, ix].clip(min=0).sum(1); prof = Cn.sum(2); prof = prof / prof.sum(1, keepdims=True)
out["cam"] = {nm: {"upper": float(prof[y == lv][:, :3].sum(1).mean()), "lower": float(prof[y == lv][:, 4:].sum(1).mean())} for lv, nm in [(1, "Positive"), (0, "Negative")]}
out["cam_profile"] = {nm: [float(x) for x in prof[y == lv].mean(0)] for lv, nm in [(1, "Positive"), (0, "Negative")]}
print("CAM", out["cam"])

# ---- per-output AUC
out["per_output"] = {p: float(roc_auc_score(y, S[keep][pn][:, j])) for j, p in enumerate(paths)}
print("top outputs", sorted(out["per_output"].items(), key=lambda t: -t[1])[:6])
# near-dup sensitivity
nd = set(j for _, j, _ in near)
kk = np.array([i not in nd for i in np.where(keep)[0]])[pn]
out["mean9_auc_no_near"] = float(roc_auc_score(y[kk], sc["mean9"][pn][kk])) if len(nd) else None
print("near-dup removed", len(nd), out["mean9_auc_no_near"])

# ---- projection with Uganda-recalibrated specificity
prev = 92e-5; N = 100000
proj = []
for k in sc:
    for t, x in out["recal"][k].items():
        tb = N * prev; nn = N - tb
        cleared = nn * x["sp_med"] + tb * (1 - x["se_med"]); missed = tb * (1 - x["se_med"])
        proj.append({"score": k, "target": t, "spec": x["sp_med"], "sens": x["se_med"], "cleared": cleared, "missed": missed})
out["projection_uganda"] = proj
print("projection mean9", [(p["target"], round(p["cleared"]), round(p["missed"], 2)) for p in proj if p["score"] == "mean9"])
json.dump(out, open(f"{RES}/records/uganda_validation_results_rerun.json", "w"), indent=1, default=float)

# ---- per-image supplementary CSV
import csv
with open(f"{P.PRIVATE}/S7_dataset3_Uganda_per_image_scores.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["image", "label", "excluded_exact_duplicate", "width", "height", "colour_channel_diff", "mean_px", "std_px", "file_bytes", *paths, "max18", "max9", "mean9"])
    for i, m in enumerate(meta):
        w.writerow([m["file"], m["label"], i in drop, m["w"], m["h"], round(m["rgb_diff"], 3), round(m["mean_px"], 2), round(m["std_px"], 2), m["bytes"], *[round(float(v), 4) for v in S[i]], *[round(float(sc_all[k][i]), 4) for k in ["max18", "max9", "mean9"]]])
print("saved")


# ---------------------------------------------------------------- final analyses reported in the manuscript
import pandas as pd
mixed_idx = set(i for g in mixed_exact for i in g)
keep2 = np.array([(i not in drop) and (i not in mixed_idx) for i in range(len(meta))])
series_all = np.array([m["source"] for m in meta])
L2 = lab_all[keep2]; SR = series_all[keep2]; SC = {k: v[keep2] for k, v in sc_all.items()}; C2 = U["cams"][keep2].astype(np.float32)
pn2 = L2 != "Others"; y2 = (L2[pn2] == "Positive").astype(int)
def evaluate(mask):
    r = {}
    for k in ["max18", "max9", "mean9"]:
        s = SC[k][pn2][mask]; yy = y2[mask]; r[k] = {"auc": boot_auc(yy, s)}
        for tg, thr in locked[k].items():
            r[k][tg] = {"sens": cp(int(((s >= thr) & (yy == 1)).sum()), int((yy == 1).sum())), "spec": cp(int(((s < thr) & (yy == 0)).sum()), int((yy == 0).sum()))}
    return r
final = {"n": {k: int((L2 == k).sum()) for k in ["Positive", "Negative", "Others"]}, "excluded_conflicting": len(mixed_idx),
         "all": evaluate(np.ones(pn2.sum(), bool)), "series": {}}
for s_ in ["digital", "tinted", "lacuna_1", "lacuna_2"]:
    mk = SR[pn2] == s_
    final["series"][s_] = {"n_pos": int(y2[mk].sum()), "n_neg": int((y2[mk] == 0).sum()), **evaluate(mk)}
dm = SR[pn2] == "digital"
final["recal_all"] = {k: split_spec(SC[k][pn2], y2) for k in SC}
final["recal_digital"] = {k: split_spec(SC[k][pn2][dm], y2[dm]) for k in SC}
final["others_flagged"] = {k: {t: float((SC[k][L2 == "Others"] >= thr).mean()) for t, thr in locked[k].items()} for k in SC}
json.dump(final, open(f"{RES}/records/uganda_validation_final_rerun.json", "w"), indent=1, default=float)
names = {"max18": "Any abnormality (max of 18)", "max9": "TB subset (max of 9)", "mean9": "TB subset (mean of 9)"}
rows = []
for lbl, r, n1, n0 in [("All Ugandan images", final["all"], final["n"]["Positive"], final["n"]["Negative"])] + [(s_, final["series"][s_], final["series"][s_]["n_pos"], final["series"][s_]["n_neg"]) for s_ in final["series"]]:
    for j, k in enumerate(["max18", "max9", "mean9"]):
        a = r[k]["auc"]
        rows.append([f"{lbl} ({n1}/{n0})" if j == 0 else "", names[k], f"{a[0]:.3f} ({a[1]:.3f}-{a[2]:.3f})",
                     *[f"{100*r[k][t]['sens'][0]:.1f} / {100*r[k][t]['spec'][0]:.1f}" for t in ["0.99", "0.95", "0.9"]]])
pd.DataFrame(rows, columns=["Image group (TB/TB-negative)", "Score", "AUC (95% CI)", "99% threshold: sens/spec", "95%: sens/spec", "90%: sens/spec"]).to_csv(f"{RES}/tables/table5_uganda_rerun.csv", index=False)
print(pd.DataFrame(rows).to_string())
