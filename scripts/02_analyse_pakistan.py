"""Dataset 1 (Pakistan): discrimination, per-output AUCs, a single 30/70 calibration split and image-property shortcut checks.
Run after: python scripts/01_score_dataset.py pakistan"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import paths as P

import json
import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

R = np.load(P.work("pakistan_results.npz"))
meta = json.load(open(P.work("pakistan_meta.json")))
dups = json.load(open(P.work("pakistan_dups.json")))
S, F, C = R["scores"], R["feats"], R["cams"]
P = [str(p) for p in R["pathologies"]]
y = np.array([m["label"] for m in meta])
files = [m["file"] for m in meta]
rng = np.random.default_rng(2026)
out = {}

# ---- dedupe (exact duplicates: keep first file of each group)
drop = set()
for g in dups["exact"]:
    for p in sorted(g)[1:]:
        drop.add(p)
keep = np.array([f not in drop for f in files])
out["n_total"] = {"tb": int((y == 1).sum()), "normal": int((y == 0).sum())}
out["n_dedup"] = {"tb": int(((y == 1) & keep).sum()), "normal": int(((y == 0) & keep).sum())}
out["dup_files_dropped"] = len(drop)
sq = np.array([m["h"] == m["w"] for m in meta])
out["nonsquare"] = {"tb": int(((~sq) & (y == 1)).sum()), "normal": int(((~sq) & (y == 0)).sum())}

S, F, C, y, files = S[keep], F[keep], C[keep], y[keep], [f for f, k in zip(files, keep) if k]
meta = [m for m, k in zip(meta, keep) if k]
sq = sq[keep]

TB9 = ["Consolidation", "Infiltration", "Fibrosis", "Pleural_Thickening", "Effusion", "Nodule", "Mass", "Lung Lesion", "Lung Opacity"]
ti = [P.index(p) for p in TB9]
pi = P.index("Pneumonia")
comp = {
    "Any abnormality (max of 18)": S.max(1),
    "TB subset (max of 9)": S[:, ti].max(1),
    "TB subset + pneumonia (max of 10)": S[:, ti + [pi]].max(1),
}


def boot_auc(yv, s, B=2000):
    a = roc_auc_score(yv, s)
    idx1, idx0 = np.where(yv == 1)[0], np.where(yv == 0)[0]
    bs = []
    for _ in range(B):
        i = np.concatenate([rng.choice(idx1, len(idx1)), rng.choice(idx0, len(idx0))])
        bs.append(roc_auc_score(yv[i], s[i]))
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return float(a), float(lo), float(hi)


def wilson(k, n):
    if n == 0:
        return (np.nan, np.nan, np.nan)
    lo = stats.beta.ppf(0.025, k, n - k + 1) if k > 0 else 0.0
    hi = stats.beta.ppf(0.975, k + 1, n - k) if k < n else 1.0
    return (k / n, lo, hi)


def ops(yv, s, t):
    tp = int(((s >= t) & (yv == 1)).sum()); fn = int(((s < t) & (yv == 1)).sum())
    tn = int(((s < t) & (yv == 0)).sum()); fp = int(((s >= t) & (yv == 0)).sum())
    se = wilson(tp, tp + fn); sp = wilson(tn, tn + fp)
    return {"thr": float(t), "tp": tp, "fn": fn, "tn": tn, "fp": fp,
            "sens": se, "spec": sp,
            "ppv": tp / (tp + fp) if tp + fp else np.nan, "npv": tn / (tn + fn) if tn + fn else np.nan,
            "cleared": (tn + fn) / len(yv)}


def npv_at(se, sp, prev):
    return sp * (1 - prev) / (sp * (1 - prev) + (1 - se) * prev)


# ---- per-label
per = []
for k, p in enumerate(P):
    s = S[:, k]
    a, lo, hi = boot_auc(y, s, 1000)
    per.append({"label": p, "auc": a, "lo": lo, "hi": hi,
                "med_tb": float(np.median(s[y == 1])), "iqr_tb": [float(x) for x in np.percentile(s[y == 1], [25, 75])],
                "med_no": float(np.median(s[y == 0])), "iqr_no": [float(x) for x in np.percentile(s[y == 0], [25, 75])],
                "pos_tb": float((s[y == 1] >= 0.5).mean()), "pos_no": float((s[y == 0] >= 0.5).mean()),
                "top_tb": float((S[y == 1].argmax(1) == k).mean()), "top_no": float((S[y == 0].argmax(1) == k).mean())})
out["per_label"] = sorted(per, key=lambda r: -r["auc"])

# ---- composite scores: full data
out["composite"] = {}
for name, s in comp.items():
    a, lo, hi = boot_auc(y, s)
    r = {"auc": (a, lo, hi), "at_0.5": ops(y, s, 0.5)}
    fpr, tpr, thr = roc_curve(y, s)
    for target in [0.99, 0.95, 0.90]:
        j = np.argmax(tpr >= target)
        r[f"at_sens_{target}"] = ops(y, s, thr[j])
    # WHO TPP: spec at 90% sens
    out["composite"][name] = r

# ---- split: thresholds on 30%, evaluate on 70%
idx = np.arange(len(y))
cal, ev = train_test_split(idx, test_size=0.7, stratify=y, random_state=2026)
out["split"] = {"cal_n": len(cal), "ev_n": len(ev)}
for name, s in comp.items():
    fpr, tpr, thr = roc_curve(y[cal], s[cal])
    res = {}
    for target in [0.99, 0.95, 0.90]:
        t = thr[np.argmax(tpr >= target)]
        res[str(target)] = ops(y[ev], s[ev], t)
    out["split"][name] = res

# ---- number of labels >=0.5 per image
npos = (S >= 0.5).sum(1)
out["n_labels_pos"] = {"tb_median": float(np.median(npos[y == 1])), "tb_iqr": [float(x) for x in np.percentile(npos[y == 1], [25, 75])],
                       "no_median": float(np.median(npos[y == 0])), "no_iqr": [float(x) for x in np.percentile(npos[y == 0], [25, 75])],
                       "tb_zero": float((npos[y == 1] == 0).mean()), "no_zero": float((npos[y == 0] == 0).mean())}

# ---- co-occurrence pattern among TB images (most common label combos among TB-subset labels >=0.5)
from collections import Counter
combo = Counter()
for s in S[y == 1]:
    pos = tuple(P[k] for k in ti if s[k] >= 0.5)
    combo[pos] += 1
out["tb_combos"] = [(list(k), v) for k, v in combo.most_common(8)]

# ---- CAM vertical distribution for top TB-subset label
def cam_rows(i):
    k = ti[int(np.argmax(S[i, ti]))]
    m = np.maximum(C[i, k], 0)
    tot = m.sum()
    if tot <= 0:
        return np.full(7, np.nan)
    return m.sum(1) / tot

rows = np.array([cam_rows(i) for i in range(len(y))])
upper = np.nansum(rows[:, :3], 1); lower = np.nansum(rows[:, 4:], 1)
out["cam"] = {"tb_upper_med": float(np.nanmedian(upper[y == 1])), "tb_lower_med": float(np.nanmedian(lower[y == 1])),
              "no_upper_med": float(np.nanmedian(upper[y == 0])), "no_lower_med": float(np.nanmedian(lower[y == 0])),
              "tb_upper_gt_lower": float(np.mean(upper[y == 1] > lower[y == 1])),
              "no_upper_gt_lower": float(np.mean(upper[y == 0] > lower[y == 0])),
              "mw_p": float(stats.mannwhitneyu(upper[y == 1] - lower[y == 1], upper[y == 0] - lower[y == 0]).pvalue),
              "tb_rows_mean": [float(x) for x in np.nanmean(rows[y == 1], 0)],
              "no_rows_mean": [float(x) for x in np.nanmean(rows[y == 0], 0)]}

# ---- shortcut / confounding checks
X_img = np.array([[m["mean_px"], m["std_px"], m["h"] / m["w"], m["bytes"], m["rgb_diff"]] for m in meta])
cv = StratifiedKFold(5, shuffle=True, random_state=2026)
lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
p_img = cross_val_predict(lr, X_img, y, cv=cv, method="predict_proba")[:, 1]
out["shortcut_imgstats_auc"] = boot_auc(y, p_img, 500)
out["imgstats"] = {k: {"tb": [float(np.median(X_img[y == 1, j])), *[float(v) for v in np.percentile(X_img[y == 1, j], [25, 75])]],
                       "no": [float(np.median(X_img[y == 0, j])), *[float(v) for v in np.percentile(X_img[y == 0, j], [25, 75])]]}
                   for j, k in enumerate(["mean_px", "std_px", "aspect", "bytes", "rgb_diff"])}

lr2 = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, C=0.1))
p_feat = cross_val_predict(lr2, F, y, cv=cv, method="predict_proba")[:, 1]
out["probe_feat_auc"] = boot_auc(y, p_feat, 500)
lr3 = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
p_18 = cross_val_predict(lr3, S, y, cv=cv, method="predict_proba")[:, 1]
out["probe_18_auc"] = boot_auc(y, p_18, 500)
lr3.fit(S, y)
coef = lr3[-1].coef_[0]
out["probe_18_coef"] = sorted([(P[k], float(coef[k])) for k in range(18)], key=lambda t: -abs(t[1]))
# probe: ops at 0.5 for 18-output combination
out["probe_18_ops"] = ops(y, p_18, 0.5)
out["probe_feat_ops"] = ops(y, p_feat, 0.5)

# square-only sensitivity analysis
for name, s in comp.items():
    out.setdefault("square_only", {})[name] = boot_auc(y[sq], s[sq], 500)

# ---- extremes for visual review
anyS = comp["Any abnormality (max of 18)"]
o = np.argsort(anyS)
out["lowest_tb"] = [(files[i], float(anyS[i])) for i in o if y[i] == 1][:12]
out["highest_no"] = [(files[i], float(anyS[i])) for i in o[::-1] if y[i] == 0][:12]

np.savez(P.work("pakistan_derived.npz"), y=y, anyS=anyS, tbS=comp["TB subset (max of 9)"], p18=p_18, pfeat=p_feat, pimg=p_img, S=S, rows=rows)
json.dump(out, open(P.work("pakistan_analysis.json"), "w"), indent=1, default=float)
print(json.dumps({k: out[k] for k in ["n_total", "n_dedup", "dup_files_dropped", "nonsquare"]}, indent=1))
for r in out["per_label"]:
    print(f"{r['label']:28s} AUC {r['auc']:.3f} ({r['lo']:.3f}-{r['hi']:.3f}) medTB {r['med_tb']:.2f} medN {r['med_no']:.2f} pos TB {r['pos_tb']:.2f} N {r['pos_no']:.2f} top TB {r['top_tb']:.2f}")
for n, r in out["composite"].items():
    print(n, "AUC", [round(v, 3) for v in r["auc"]])
    for k in ["at_0.5", "at_sens_0.99", "at_sens_0.95", "at_sens_0.9"]:
        o_ = r[k]; print("  ", k, "thr %.3f sens %.3f spec %.3f (%.3f-%.3f) cleared %.3f fn %d" % (o_["thr"], o_["sens"][0], o_["spec"][0], o_["spec"][1], o_["spec"][2], o_["cleared"], o_["fn"]))
print("split", json.dumps(out["split"], default=float)[:1500])
print("npos", out["n_labels_pos"]); print("combos", out["tb_combos"]); print("cam", out["cam"])
print("imgstats auc", out["shortcut_imgstats_auc"], out["imgstats"])
print("probe feat", out["probe_feat_auc"], "probe18", out["probe_18_auc"], out["probe_18_coef"][:6])
print("square only", out["square_only"])
print("lowest tb", out["lowest_tb"][:6]); print("highest no", out["highest_no"][:6])
