"""Lock thresholds on the Pakistani data, then validate on the Kaggle TB Chest X-ray Database (Rahman et al.).

    python scripts/03_validate_kaggle.py --lock      # writes results/records/locked_thresholds.json (run once, before scoring kaggle)
    python scripts/03_validate_kaggle.py             # external validation at the locked thresholds

In the study the thresholds were locked and time-stamped (results/records/locked_thresholds_before_external_validation.json)
before the Kaggle images were scored. Re-running --lock overwrites only results/records/locked_thresholds.json.
"""
import argparse, datetime, json, os, sys
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict, StratifiedKFold

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import paths as P

TB9 = ["Consolidation", "Infiltration", "Fibrosis", "Pleural_Thickening", "Effusion", "Nodule", "Mass", "Lung Lesion", "Lung Opacity"]
REC = os.path.join(P.RESULTS, "records")


def load(name):
    R = np.load(P.work(f"{name}_results.npz")); meta = json.load(open(P.work(f"{name}_meta.json")))
    dups = json.load(open(P.work(f"{name}_dups.json")))
    return R, meta, dups


def scoreset(S, names):
    ti = [names.index(p) for p in TB9]
    return {"max18": S.max(1), "max9": S[:, ti].max(1), "mean9": S[:, ti].mean(1)}


rng = np.random.default_rng(7)
def boot_auc(yv, s, B=2000):
    i1, i0 = np.where(yv == 1)[0], np.where(yv == 0)[0]; bs = []
    for _ in range(B):
        i = np.concatenate([rng.choice(i1, len(i1)), rng.choice(i0, len(i0))]); bs.append(roc_auc_score(yv[i], s[i]))
    return [float(roc_auc_score(yv, s)), *[float(v) for v in np.percentile(bs, [2.5, 97.5])]]


def cp(k, n):  # Clopper-Pearson 95% interval
    return [k / n, stats.beta.ppf(.025, k, n - k + 1) if k else 0., stats.beta.ppf(.975, k + 1, n - k) if k < n else 1.]


def split_spec(s, yv, targets=(0.99, 0.95, 0.90), B=500, seed=11):
    """Thresholds set on a random 30% of TB images, sensitivity/specificity measured on the other 70%."""
    r = np.random.default_rng(seed); out = {t: {"se": [], "sp": []} for t in targets}
    i1, i0 = np.where(yv == 1)[0], np.where(yv == 0)[0]
    for _ in range(B):
        c1 = r.permutation(i1); c0 = r.permutation(i0); k1 = int(.3 * len(i1)); k0 = int(.3 * len(i0))
        for t in targets:
            thr = np.quantile(s[c1[:k1]], 1 - t)
            out[t]["se"].append((s[c1[k1:]] >= thr).mean()); out[t]["sp"].append((s[c0[k0:]] < thr).mean())
    return {str(t): {"se_med": float(np.median(v["se"])), "sp_med": float(np.median(v["sp"])),
                     "sp_ci": [float(x) for x in np.percentile(v["sp"], [2.5, 97.5])],
                     "tpp": float(np.mean((np.array(v["se"]) >= .9) & (np.array(v["sp"]) >= .7)))} for t, v in out.items()}


def lock():
    R, meta, dups = load("pakistan")
    names = [str(p) for p in R["pathologies"]]
    drop = set(f for g in dups["exact"] for f in sorted(g)[1:])
    keep = np.array([m["file"] not in drop for m in meta])
    y = np.array([m["label"] for m, k in zip(meta, keep) if k])
    locked = {}
    for k, s in scoreset(R["scores"][keep], names).items():
        f, t, th = roc_curve(y, s)
        locked[k] = {str(tg): float(th[np.argmax(t >= tg)]) for tg in (0.99, 0.95, 0.90)}
    json.dump({"locked_at": datetime.datetime.now().isoformat(), "thresholds_from": f"Pakistan dataset, {keep.sum()} de-duplicated images",
               "thresholds": locked}, open(os.path.join(REC, "locked_thresholds.json"), "w"), indent=1)
    print(json.dumps(locked, indent=1))


def validate():
    lf = os.path.join(REC, "locked_thresholds.json")
    if not os.path.exists(lf): lf = os.path.join(REC, "locked_thresholds_before_external_validation.json")
    locked = json.load(open(lf))["thresholds"]
    R, meta, dups = load("kaggle")
    names = [str(p) for p in R["pathologies"]]
    drop = set(f for g in dups["exact"] for f in sorted(g)[1:])
    keep = np.array([m["file"] not in drop for m in meta])
    m2 = [m for m, k in zip(meta, keep) if k]
    lab = np.array([m["label"] for m in m2]); src = np.array([m["source"] for m in m2])
    sc = scoreset(R["scores"][keep], names); C = R["cams"][keep].astype(np.float32)
    cohorts = {"NLM": src == "NLM", "Belarus TB vs NLM normal": (src == "Belarus") | ((src == "NLM") & (lab == 0))}
    out = {"n": {c: [int((mk & (lab == 1)).sum()), int((mk & (lab == 0)).sum())] for c, mk in cohorts.items()}, "ext": {}}
    for c, mk in cohorts.items():
        yv = lab[mk]; out["ext"][c] = {}
        for k, s in sc.items():
            sv = s[mk]; r = {"auc": boot_auc(yv, sv)}
            for tg, thr in locked[k].items():
                tp = int(((sv >= thr) & (yv == 1)).sum()); tn = int(((sv < thr) & (yv == 0)).sum())
                r[tg] = {"sens": cp(tp, int((yv == 1).sum())), "spec": cp(tn, int((yv == 0).sum()))}
            out["ext"][c][k] = r
            print(c, k, "AUC %.3f (%.3f-%.3f)" % tuple(r["auc"]), {t: (round(100 * r[t]["sens"][0], 1), round(100 * r[t]["spec"][0], 1)) for t in ["0.99", "0.95", "0.9"]})
    # specificity on RSNA normals (in the model's training data) vs NLM normals
    out["training_overlap"] = {f"{k}_{tg}": {"spec_RSNA": cp(int((sc[k][src == "RSNA"] < thr).sum()), int((src == "RSNA").sum())),
                                            "spec_NLM_normal": cp(int((sc[k][(src == "NLM") & (lab == 0)] < thr).sum()), int(((src == "NLM") & (lab == 0)).sum()))}
                               for k in ["max18", "mean9"] for tg, thr in locked[k].items()}
    nlm = src == "NLM"; yN = lab[nlm]
    out["recal_NLM"] = {k: split_spec(sc[k][nlm], yN) for k in sc}
    X = np.array([[m["rgb_diff"], m["mean_px"], m["std_px"], np.log(m["bytes"])] for m in m2])[nlm]
    Xs = (X - X.mean(0)) / X.std(0); cv = StratifiedKFold(5, shuffle=True, random_state=0)
    out["image_property_auc_NLM"] = boot_auc(yN, cross_val_predict(LogisticRegression(max_iter=2000), Xs, yN, cv=cv, method="predict_proba")[:, 1])
    # untinted (grey-scale) TB images only (exploratory)
    gm = nlm & ((lab == 0) | (np.array([m["rgb_diff"] for m in m2]) == 0))
    out["untinted"] = {k: boot_auc(lab[gm], sc[k][gm]) for k in sc}
    out["untinted_sens_locked_mean9"] = {tg: float((sc["mean9"][gm & (lab == 1)] >= thr).mean()) for tg, thr in locked["mean9"].items()}
    ti = [names.index(p) for p in TB9]
    prof = C[nlm][:, ti].clip(min=0).sum(1).sum(2); prof = prof / prof.sum(1, keepdims=True)
    out["cam_NLM"] = {nm: {"upper": float(prof[yN == lv][:, :3].sum(1).mean()), "lower": float(prof[yN == lv][:, 4:].sum(1).mean())} for lv, nm in [(1, "TB"), (0, "normal")]}
    near = set(sorted(p[:2])[1] for p in dups["near"])
    kn = np.array([m["file"] not in near for m in m2]) & nlm
    out["mean9_auc_without_near_duplicates"] = float(roc_auc_score(lab[kn], sc["mean9"][kn]))
    json.dump(out, open(os.path.join(REC, "kaggle_validation_rerun.json"), "w"), indent=1, default=float)
    print("untinted AUC", {k: round(v[0], 3) for k, v in out["untinted"].items()}, "image-property AUC", round(out["image_property_auc_NLM"][0], 3))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--lock", action="store_true"); a = ap.parse_args()
    lock() if a.lock else validate()
