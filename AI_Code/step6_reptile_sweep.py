# step6_reptile_sweep.py  -  how we found the best Reptile settings.
# A step-by-step (one setting at a time) search, like a sensitivity study:
#   start from the default settings; Step 1 tries several inner step sizes and keeps the best;
#   Step 2 tries several numbers of inner steps k with that; Step 3 the outer step size epsilon;
#   Step 4 the robot runs per inner step K. Every setting gets the SAME training budget
#   (train_trajectories robot runs; fewer iterations if one iteration uses more runs) and 2 seeds.
# The best value is picked on VALIDATION masses (x1.0 and x1.5) that are not test masses, so the
# test results are not used for tuning. Test masses are also scored, for the report.
# Finally the best settings are trained with all 5 seeds and saved as "reptile_tuned" for step 5.
#   python step6_reptile_sweep.py              -> run the whole search (uses `workers` CPU cores)
#   python step6_reptile_sweep.py --report     -> only remake the table and figure
import os
import sys
import json
import time
import shutil
import argparse
import subprocess
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from common import *

folder = output_folder("step6_reptile_sweep")
validation_masses = [1.0, 1.5]
tune_seeds = [0, 1]
workers = 4
default = {"inner_lr": 0.1, "k": 3, "eps": 0.5, "K": 10}
stages = [("inner_lr", "Inner step size alpha", [0.03, 0.1, 0.3, 0.5, 1.0]),
          ("k", "Inner steps k", [1, 3, 5]),
          ("eps", "Outer step size epsilon", [0.25, 0.5, 1.0]),
          ("K", "Robot runs per inner step K", [10, 20])]


def name_of(cfg):
    if cfg == default:
        return "reptile"                    # the default Reptile is the one trained in step 4
    return f"reptile_a{cfg['inner_lr']}_k{cfg['k']}_e{cfg['eps']}_K{cfg['K']}"


def train_and_score(cfg, seed):
    # (runs in its own process) train Reptile with these settings, then test it on every mass
    import step4_train_methods as s4
    torch.set_num_threads(1)
    s4.reptile_inner_lr, s4.reptile_inner_steps, s4.reptile_lr = cfg["inner_lr"], cfg["k"], cfg["eps"]
    s4.trajectories_per_step = cfg["K"]     # only Reptile's TRAINING uses K; testing always uses 10 runs
    name = name_of(cfg)
    if name == "reptile":
        while not os.path.exists(weights_path(name, seed)):   # being trained by step 4: wait for it
            time.sleep(20)
    else:
        s4.train_one("reptile", seed, name=name, curve_folder=folder)
    policy = Policy()
    policy.load_state_dict(torch.load(weights_path(name, seed)))
    np.random.seed(1000 + seed)
    torch.manual_seed(1000 + seed)
    cheetah = MassCheetah(seed=1000 + seed)
    rows = []
    for mass in validation_masses + test_masses_inside + test_masses_outside:
        scores = adapt_and_measure(cheetah, policy, mass)
        rows += [[name, seed, mass, step, round(score, 2)] for step, score in enumerate(scores)]
    os.makedirs(f"{folder}/rows", exist_ok=True)
    save_csv(f"{folder}/rows/{name}_seed{seed}.csv", ["name", "seed", "mass", "adapt_steps", "return"], rows)


def load_rows(name):
    rows = []
    for seed in seeds:
        file = f"{folder}/rows/{name}_seed{seed}.csv"
        if os.path.exists(file):
            for line in open(file).read().strip().split("\n")[1:]:
                _, s, mass, step, ret = line.split(",")
                rows.append((int(s), float(mass), int(step), float(ret)))
    return rows


def score(name, masses, step=test_adapt_steps, only_seeds=None):
    # average over masses per seed, then mean and std over seeds
    rows = load_rows(name)
    use = sorted({r[0] for r in rows if only_seeds is None or r[0] in only_seeds})
    per_seed = [np.mean([r[3] for r in rows if r[0] == s and r[1] in masses and r[2] == step]) for s in use]
    return (float(np.mean(per_seed)), float(np.std(per_seed)), len(per_seed)) if per_seed else (np.nan, np.nan, 0)


def run_many(jobs):
    # jobs: list of (cfg, seed); each runs in a separate process, `workers` at a time
    def one(job):
        cfg, seed = job
        if os.path.exists(f"{folder}/rows/{name_of(cfg)}_seed{seed}.csv"):
            return
        log = open(f"{folder}/log_{name_of(cfg)}_seed{seed}.txt", "w")
        subprocess.run([sys.executable, __file__, "--one", json.dumps(cfg), "--seed", str(seed)],
                       stdout=log, stderr=subprocess.STDOUT, cwd=here)
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(one, jobs))


def search():
    best = dict(default)
    log = []
    for number, (key, title, values) in enumerate(stages, 1):
        configs = [{**best, key: v} for v in values]
        run_many([(cfg, s) for cfg in configs for s in tune_seeds])
        results = [(v, score(name_of(cfg), validation_masses, only_seeds=tune_seeds)[0]) for v, cfg in zip(values, configs)]
        chosen = max(results, key=lambda r: r[1])[0]
        print(f"Step {number} ({title}): " + ", ".join(f"{v}: {s:.1f}" for v, s in results) + f"  -> keep {chosen}", flush=True)
        log.append({"step": number, "setting": key, "values": values, "base": dict(best), "chosen": chosen})
        best[key] = chosen
    json.dump({"default": default, "best": best, "steps": log, "validation_masses": validation_masses,
               "tune_seeds": tune_seeds}, open(f"{folder}/search_log.json", "w"), indent=1)
    # final: the best settings with every seed, saved under the name "reptile_tuned" for step 5
    run_many([(best, s) for s in seeds])
    for s in seeds:
        shutil.copy(weights_path(name_of(best), s), weights_path("reptile_tuned", s))
    print("Best Reptile settings:", best)


def report():
    info = json.load(open(f"{folder}/search_log.json"))
    table = []
    for st in info["steps"]:
        for v in st["values"]:
            cfg = {**st["base"], st["setting"]: v}
            n = name_of(cfg)
            val = score(n, info["validation_masses"], only_seeds=info["tune_seeds"])
            inside = score(n, test_masses_inside, only_seeds=info["tune_seeds"])
            outside = score(n, test_masses_outside, only_seeds=info["tune_seeds"])
            table.append([st["step"], st["setting"], v, cfg["inner_lr"], cfg["k"], cfg["eps"], cfg["K"], val[2],
                          round(val[0], 1), round(val[1], 1), round(inside[0], 1), round(inside[1], 1),
                          round(outside[0], 1), round(outside[1], 1), "yes" if v == st["chosen"] else ""])
    save_csv(f"{folder}/tuning_table.csv",
             ["step", "setting", "value", "inner_lr", "k", "eps", "K", "seeds", "validation_mean", "validation_std",
              "test_in_range_mean", "test_in_range_std", "test_out_of_range_mean", "test_out_of_range_std", "chosen"], table)
    with open(f"{folder}/tuning_table.txt", "w") as f:
        f.write(f"Reptile step-by-step search. Return after {test_adapt_steps} adaptation steps, mean (std) over "
                f"{len(info['tune_seeds'])} seeds. Picked on validation masses {info['validation_masses']}.\n")
        f.write(f"{'step':>4s} {'setting':>9s} {'value':>6s} | {'validation':>15s} | {'test in-range':>15s} | {'test out-of-range':>17s} | chosen\n")
        for t in table:
            f.write(f"{t[0]:4d} {t[1]:>9s} {t[2]:6} | {t[8]:7.1f} ({t[9]:5.1f}) | {t[10]:7.1f} ({t[11]:5.1f}) | "
                    f"{t[12]:9.1f} ({t[13]:5.1f}) | {t[14]}\n")
        f.write(f"\nDefault: {info['default']}\nBest:    {info['best']}\n")
    print(open(f"{folder}/tuning_table.txt").read())

    # figure: panels (a)-(d) one per search step, (e) default vs tuned adaptation curves
    fig, axes = plt.subplots(1, 5, figsize=(15, 3.0))
    for ax, st, (key, title, _) in zip(axes, info["steps"], stages):
        rows = [t for t in table if t[0] == st["step"]]
        x = np.arange(len(rows))
        for col, label, color in ((8, f"validation x{info['validation_masses']}", "tab:green"),
                                  (10, "test in range", "tab:blue"), (12, "test out of range", "tab:red")):
            ax.errorbar(x, [r[col] for r in rows], yerr=[r[col + 1] for r in rows], marker="o", markersize=3,
                        capsize=2, label=label, color=color)
        chosen = [i for i, r in enumerate(rows) if r[14]][0]
        ax.axvline(chosen, color="gray", linestyle=":", linewidth=1)
        ax.set_xticks(x, [str(r[2]) for r in rows])
        ax.set_title(f"({'abcd'[st['step'] - 1]}) Step {st['step']}: {title}", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel(f"Return after {test_adapt_steps} steps", fontsize=8)
    axes[0].legend(fontsize=6)
    ax = axes[4]
    steps = list(range(test_adapt_steps + 1))
    # uses the 5-seed results of step 5 (default = "reptile", tuned = "reptile_tuned")
    s5 = [l.split(",") for l in open(f"{output_folder('step5_compare')}/all_results.csv").read().strip().split("\n")[1:]]
    def s5_stat(method, mass, step):
        v = [float(r[4]) for r in s5 if r[1] == method and float(r[2]) == mass and int(r[3]) == step]
        return (np.mean(v), np.std(v)) if v else (np.nan, np.nan)
    for n, label, style in (("reptile", "default", "--"), ("reptile_tuned", "tuned", "-")):
        for mass, color in ((1.3, "tab:blue"), (3.5, "tab:red")):
            m = [s5_stat(n, mass, s)[0] for s in steps]
            sd = [s5_stat(n, mass, s)[1] for s in steps]
            if not np.isnan(m[0]):
                ax.errorbar(steps, m, yerr=sd, linestyle=style, marker="o", markersize=3, capsize=2, color=color,
                            label=f"{label}, mass x{mass}")
    ax.set_title("(e) Default vs tuned Reptile (5 seeds, test masses)", fontsize=8)
    ax.set_xlabel("Adaptation steps", fontsize=8)
    ax.set_xticks(steps)
    ax.tick_params(labelsize=7)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=6)
    plt.tight_layout()
    plt.savefig(f"{folder}/reptile_tuning.png", dpi=300)
    plt.savefig(f"{folder}/reptile_tuning.pdf")
    print("Saved to:", folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--one")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--report", action="store_true")
    parser.add_argument("--workers", type=int, default=workers)
    args = parser.parse_args()
    workers = args.workers
    if args.one:
        train_and_score(json.loads(args.one), args.seed)
    elif args.report:
        report()
    else:
        search()
        report()
