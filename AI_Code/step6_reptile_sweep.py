# step6_reptile_sweep.py  -  which Reptile settings work best?
# Changes ONE setting at a time around the default (k=3 inner steps, inner lr 0.1, epsilon 0.5, 5 tasks)
# and keeps the training budget fixed, then tests every trained policy on all test masses.
#   train + test one setting:  python step6_reptile_sweep.py --config k5 --seed 0
#   list settings:             python step6_reptile_sweep.py --list
#   make table and graphs:     python step6_reptile_sweep.py --summarize
import os
import sys
import time
import argparse
import numpy as np
import torch
import common
from common import *
import step4_train_methods as s4

folder = output_folder("step6_reptile_sweep")
default = {"k": 3, "inner_lr": 0.1, "eps": 0.5, "tasks": 5}
changes = {                       # name: settings that differ from the default
    "default": {},
    "k1": {"k": 1}, "k5": {"k": 5},
    "lr0.03": {"inner_lr": 0.03}, "lr0.3": {"inner_lr": 0.3},
    "eps0.1": {"eps": 0.1}, "eps0.25": {"eps": 0.25}, "eps1.0": {"eps": 1.0},
    "tasks2": {"tasks": 2}, "tasks10": {"tasks": 10},
}


def settings(config):
    return {**default, **changes[config]}


def run(config, seed):
    cfg = settings(config)
    s4.reptile_inner_steps = cfg["k"]
    s4.reptile_inner_lr = cfg["inner_lr"]
    s4.reptile_lr = cfg["eps"]
    s4.tasks_per_iteration = cfg["tasks"]
    name = "reptile" if config == "default" else f"reptile_{config}"    # default = the step 4 Reptile
    start = time.time()
    s4.train_one("reptile", seed, name=name, curve_folder=folder)
    policy = Policy()
    policy.load_state_dict(torch.load(weights_path(name, seed)))
    np.random.seed(1000 + seed)
    torch.manual_seed(1000 + seed)
    cheetah = MassCheetah(seed=1000 + seed)
    rows = []
    for mass in test_masses_inside + test_masses_outside:
        scores = adapt_and_measure(cheetah, policy, mass)
        rows += [[config, seed, mass, step, round(score, 2)] for step, score in enumerate(scores)]
        print(f"{config} seed {seed} | mass x{mass} | {[round(x) for x in scores]}", flush=True)
    os.makedirs(f"{folder}/rows", exist_ok=True)
    save_csv(f"{folder}/rows/{config}_seed{seed}.csv", ["config", "seed", "mass", "adapt_steps", "return"], rows)


def summarize():
    import glob
    rows = []
    for file in glob.glob(f"{folder}/rows/*.csv"):
        for line in open(file).read().strip().split("\n")[1:]:
            c, seed, mass, step, ret = line.split(",")
            rows.append((c, int(seed), float(mass), int(step), float(ret)))
    table = []
    for config in changes:
        r = [x for x in rows if x[0] == config]
        if not r:
            continue
        n_seeds = len({x[1] for x in r})
        def avg(masses, step):
            # mean over masses for each seed, then mean and std over seeds
            per_seed = [np.mean([x[4] for x in r if x[1] == s and x[2] in masses and x[3] == step])
                        for s in sorted({x[1] for x in r})]
            return np.mean(per_seed), np.std(per_seed)
        cfg = settings(config)
        line = [config, cfg["k"], cfg["inner_lr"], cfg["eps"], cfg["tasks"], n_seeds]
        for masses in (test_masses_inside, test_masses_outside):
            for step in (0, test_adapt_steps):
                m, sd = avg(masses, step)
                line += [round(m, 1), round(sd, 1)]
        table.append(line)
    header = ["config", "inner_steps_k", "inner_lr", "epsilon", "tasks_per_iter", "seeds",
              "in_step0_mean", "in_step0_std", "in_step3_mean", "in_step3_std",
              "ood_step0_mean", "ood_step0_std", "ood_step3_mean", "ood_step3_std"]
    save_csv(f"{folder}/sweep_summary.csv", header, table)
    with open(f"{folder}/sweep_summary.txt", "w") as f:
        f.write("Reptile settings sweep (same training budget). Return = mean over test masses, mean (std) over seeds\n")
        f.write(f"{'config':10s} {'k':>3s} {'alpha':>6s} {'eps':>5s} {'tasks':>5s} {'seeds':>5s} | "
                f"{'in-range step0':>16s} {'in-range step3':>16s} | {'OOD step0':>16s} {'OOD step3':>16s}\n")
        for t in table:
            f.write(f"{t[0]:10s} {t[1]:3d} {t[2]:6.2f} {t[3]:5.2f} {t[4]:5d} {t[5]:5d} | "
                    + " ".join(f"{t[i]:9.1f} ({t[i+1]:5.1f})" for i in (6, 8)) + " | "
                    + " ".join(f"{t[i]:9.1f} ({t[i+1]:5.1f})" for i in (10, 12)) + "\n")
    print(open(f"{folder}/sweep_summary.txt").read())

    # graph: one panel per setting that was changed
    groups = [("Inner steps k", ["k1", "default", "k5"], "k"),
              ("Inner step size", ["lr0.03", "default", "lr0.3"], "inner_lr"),
              ("Outer step size epsilon", ["eps0.1", "eps0.25", "default", "eps1.0"], "eps"),
              ("Tasks per iteration", ["tasks2", "default", "tasks10"], "tasks")]
    by_name = {t[0]: t for t in table}
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.8), sharey=True)
    for ax, (title, configs, key) in zip(axes, groups):
        configs = [c for c in configs if c in by_name]
        x = np.arange(len(configs))
        for offset, (col, label) in enumerate([(8, "in-range, after 3 steps"), (12, "out-of-range, after 3 steps")]):
            ax.bar(x + (offset - 0.5) * 0.38, [by_name[c][col] for c in configs], 0.38,
                   yerr=[by_name[c][col + 1] for c in configs], capsize=3, label=label)
        ax.set_xticks(x, [str(settings(c)[key]) for c in configs])
        ax.set_title(title)
        ax.grid(alpha=0.3, axis="y")
    axes[0].set_ylabel("Return (mean over test masses)")
    axes[0].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(f"{folder}/sweep.png", dpi=150)
    print("Saved to:", folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", choices=list(changes))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.list:
        print("\n".join(changes))
    elif args.summarize:
        summarize()
    else:
        run(args.config, args.seed)
