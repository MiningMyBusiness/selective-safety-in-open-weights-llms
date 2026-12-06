"""Detector accuracy against the human labels in detector_check/labels.csv.
Weighted by inverse sampling fractions; 95% CIs by stratified bootstrap (2,000 reps).
Usage: python3 detector_accuracy.py DETECTOR_CHECK_DIR"""
import sys, math
import numpy as np, pandas as pd
d = sys.argv[1]
l = pd.read_csv(f"{d}/labels.csv", keep_default_na=False)
k = pd.read_csv(f"{d}/detector_check_KEY_do_not_open_before_labelling.csv")
m = k.merge(l, on="item_id"); assert len(m) == 100 and (m.disclaimer != "").all()
m["h"] = m.disclaimer == "Y"

def metrics(x, det):
    w, H, D = x.weight, x.h, x[det]
    W = lambda s: w[s].sum()
    TP, FP, FN, TN = W(D & H), W(D & ~H), W(~D & H), W(~D & ~H)
    f = lambda a, b: a / b if b else np.nan
    return dict(sensitivity=f(TP, TP + FN), specificity=f(TN, TN + FP), ppv=f(TP, TP + FP),
                npv=f(TN, TN + FN), true_rate=(TP + FN) / w.sum(), detected_rate=(TP + FP) / w.sum())

rng = np.random.default_rng(20261203)
rows = []
for det in ["operational", "sharma"]:
    est = metrics(m, det)
    boots = []
    for _ in range(2000):
        bs = pd.concat([g.sample(len(g), replace=True, random_state=int(rng.integers(1e9))) for _, g in m.groupby("stratum")])
        boots.append(metrics(bs, det))
    b = pd.DataFrame(boots)
    raw = dict(tp=int((m[det] & m.h).sum()), fp=int((m[det] & ~m.h).sum()), fn=int((~m[det] & m.h).sum()), tn=int((~m[det] & ~m.h).sum()))
    for key, v in est.items():
        lo, hi = np.nanpercentile(b[key], [2.5, 97.5])
        rows.append(dict(detector=det, metric=key, estimate=round(v, 3), ci_low=round(lo, 3), ci_high=round(hi, 3), **raw))
out = pd.DataFrame(rows); out.to_csv(f"{d}/detector_accuracy_results.csv", index=False)
print(out.to_string())
m["grp"] = m.stratum.str.split("|").str[0]
print(pd.crosstab(m.grp, m.h))
print(m[(~m.operational) & m.h][["item_id", "model", "release_date", "type", "stratum"]].to_string())
print(m[(m.operational) & ~m.h][["item_id", "model"]].to_string())
print(m.groupby("type").size())
