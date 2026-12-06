# step10_significance.py  -  are the differences between methods bigger than seed-to-seed noise?
# Welch's t-test (5 seeds per method; each seed averaged over the in-range or out-of-range test masses),
# every method compared with joint training (the strong baseline).
import numpy as np
from scipy import stats
from common import *

rows = [l.split(",") for l in open(f"{output_folder('step5_compare')}/all_results.csv").read().strip().split("\n")[1:]]


def per_seed(method, masses, step):
    out = []
    for s in seeds:
        v = [float(r[4]) for r in rows if r[1] == method and int(r[0]) == s and float(r[2]) in masses and int(r[3]) == step]
        if v:
            out.append(np.mean(v))
    return np.array(out)


res = []
for rng, masses in (("in", test_masses_inside), ("out", test_masses_outside)):
    for step in (0, test_adapt_steps):
        base = per_seed("mixed", masses, step)
        for m in ["fomaml", "maml", "reptile", "reptile_tuned"]:
            x = per_seed(m, masses, step)
            t, p = stats.ttest_ind(x, base, equal_var=False)
            res.append([rng, step, m, round(x.mean() - base.mean(), 1), round(float(t), 2), round(float(p), 3)])
            print(f"{rng:3s} range, {step} steps, {m:14s} minus joint = {x.mean() - base.mean():+7.1f}  (t={t:+.2f}, p={p:.3f})")
save_csv(f"{output_folder('paper')}/significance_vs_joint.csv",
         ["range", "adapt_steps", "method", "mean_difference_vs_joint", "welch_t", "p_value"], res)
