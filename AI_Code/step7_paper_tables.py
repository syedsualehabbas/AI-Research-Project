# step7_paper_tables.py  -  turns the step 5 / 4b / 6 / 8 results into the tables and figures of the paper
# (sized for a two-column IEEE paper). Run after steps 4b, 5, 6 (--summarize) and 8.
import os
import numpy as np
from common import *

src = output_folder("step5_compare")
out = output_folder("paper")
methods = [("scratch", "Scratch"), ("mixed", "Joint training (DR)"), ("fomaml", "FOMAML"),
           ("maml", "MAML"), ("reptile", "Reptile (default)"), ("reptile_tuned", "Reptile (tuned)")]
steps = list(range(test_adapt_steps + 1))

rows = []
for line in open(f"{src}/all_results.csv").read().strip().split("\n")[1:]:
    seed, method, mass, step, ret = line.split(",")
    rows.append((int(seed), method, float(mass), int(step), float(ret)))
oracle = {}
oracle_file = os.path.join(output_folder("step4b_oracle"), "oracle_returns.csv")
if os.path.exists(oracle_file):
    for line in open(oracle_file).read().strip().split("\n")[1:]:
        m, v = line.split(",")
        oracle[float(m)] = float(v)
methods = [(m, n) for m, n in methods if any(r[1] == m for r in rows)]
colors = {m: f"C{i}" for i, (m, _) in enumerate(methods)}      # same colour for a method in every figure


def stat(method, masses, step):
    # average over the test masses for each seed, then mean and std over seeds
    seeds = sorted({r[0] for r in rows if r[1] == method})
    per_seed = [np.mean([r[4] for r in rows if r[0] == s and r[1] == method and r[2] in masses and r[3] == step])
                for s in seeds]
    return float(np.mean(per_seed)), float(np.std(per_seed)), len(per_seed)


groups = [("in", test_masses_inside), ("out", test_masses_outside)]
csv_rows, tex = [], []
for method, name in methods:
    line = [name]
    for g, masses in groups:
        s0, s3 = stat(method, masses, 0), stat(method, masses, test_adapt_steps)
        orc = np.mean([oracle[m] for m in masses]) if all(m in oracle for m in masses) else np.nan
        csv_rows.append([method, g, s0[2]] + [round(stat(method, masses, s)[0], 1) for s in steps]
                        + [round(stat(method, masses, s)[1], 1) for s in steps] + [round(orc, 1)])
        line += [f"{s0[0]:.0f}$\\pm${s0[1]:.0f}", f"{s3[0]:.0f}$\\pm${s3[1]:.0f}", f"{s3[0] - s0[0]:+.0f}"]
    tex.append(" & ".join(line) + " \\\\")
orc_in = np.mean([oracle[m] for m in test_masses_inside if m in oracle]) if oracle else float("nan")
orc_out = np.mean([oracle[m] for m in test_masses_outside if m in oracle]) if oracle else float("nan")
n_seeds = max(stat(m, test_masses_inside, 0)[2] for m, _ in methods)
save_csv(f"{out}/main_table.csv", ["method", "range", "seeds"] + [f"step{s}_mean" for s in steps]
         + [f"step{s}_std" for s in steps] + ["oracle_mean"], csv_rows)
with open(f"{out}/main_table.tex", "w") as f:
    f.write("\\begin{table}[t]\n\\centering\n\\caption{Return before (0) and after 3 adaptation steps "
            f"(mean $\\pm$ std over {n_seeds} seeds). In range: mass $\\times${test_masses_inside}; "
            f"out of range: $\\times${test_masses_outside}. Oracle: {orc_in:.0f} / {orc_out:.0f}.}}\n"
            "\\label{tab:main}\n\\setlength{\\tabcolsep}{3pt}\n\\begin{tabular}{lcccccc}\n\\hline\n"
            "& \\multicolumn{3}{c}{In range} & \\multicolumn{3}{c}{Out of range} \\\\\n"
            "Method & 0 & 3 & $\\Delta$ & 0 & 3 & $\\Delta$ \\\\\n\\hline\n" + "\n".join(tex)
            + "\n\\hline\n\\end{tabular}\n\\end{table}\n")
print(open(f"{out}/main_table.tex").read())

# per-mass table (step 0 and step 3), for the appendix
per_mass = []
for method, name in methods:
    for mass in test_masses_inside + test_masses_outside:
        for step in (0, test_adapt_steps):
            m, sd, n = stat(method, [mass], step)
            per_mass.append([method, mass, step, round(m, 1), round(sd, 1), n, oracle.get(mass, "")])
save_csv(f"{out}/per_mass_table.csv", ["method", "mass", "adapt_steps", "mean", "std", "seeds", "oracle"], per_mass)

# figure 1 (one column): averaged adaptation curves, in range and out of range
fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0))
for ax, (g, masses), orc in zip(axes, groups, (orc_in, orc_out)):
    for method, name in methods:
        m = np.array([stat(method, masses, s)[0] for s in steps]); sd = np.array([stat(method, masses, s)[1] for s in steps])
        ax.plot(steps, m, marker="o", markersize=3, label=name, color=colors[method])
        ax.fill_between(steps, m - sd, m + sd, alpha=0.12, color=colors[method])
    if not np.isnan(orc):
        ax.axhline(orc, color="black", linestyle="--", linewidth=1, label="Oracle")
    ax.set_title(("In range " if g == "in" else "Out of range ") + "x" + ", x".join(map(str, masses)), fontsize=9)
    ax.set_xlabel("Adaptation steps (K=10 runs each)", fontsize=8)
    ax.set_xticks(steps)
    ax.tick_params(labelsize=8)
    ax.grid(alpha=0.3)
axes[0].set_ylabel("Return (200 steps)", fontsize=8)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=7, frameon=False)
plt.tight_layout(rect=(0, 0.13, 1, 1))
plt.savefig(f"{out}/fig_adaptation_in_vs_out.png", dpi=300)
plt.savefig(f"{out}/fig_adaptation_in_vs_out.pdf")

# figure 2: return after 3 steps as a function of mass (how far does each method's advantage last?)
fig, ax = plt.subplots(figsize=(3.5, 2.6))
all_masses = test_masses_inside + test_masses_outside
for method, name in methods:
    if method == "scratch":
        continue
    m = [stat(method, [x], test_adapt_steps)[0] for x in all_masses]
    sd = [stat(method, [x], test_adapt_steps)[1] for x in all_masses]
    ax.errorbar(all_masses, m, yerr=sd, marker="o", markersize=3, capsize=2, label=name, color=colors[method])
if oracle:
    ax.plot(sorted(oracle), [oracle[k] for k in sorted(oracle)], "k--", linewidth=1, label="Oracle")
ax.axvspan(*train_mass_range, color="gray", alpha=0.1, label="training range")
ax.set_xlabel("Body mass (x normal)", fontsize=8)
ax.set_ylabel("Return after 3 steps", fontsize=8)
ax.tick_params(labelsize=8)
ax.grid(alpha=0.3)
ax.legend(fontsize=5.5, loc="upper right")
plt.tight_layout()
plt.savefig(f"{out}/fig_return_vs_mass.png", dpi=300)
plt.savefig(f"{out}/fig_return_vs_mass.pdf")
print("Saved to:", out)
