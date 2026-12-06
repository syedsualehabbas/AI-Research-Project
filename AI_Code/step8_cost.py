# step8_cost.py  -  how expensive is each method? Runs a few training iterations of ONE method in a
# fresh process and records time per iteration (split into robot simulation vs learning) and peak memory.
#   python step8_cost.py            -> all methods, one after another, then a table
import os
import sys
import time
import json
import resource
import subprocess
import numpy as np
import torch
from common import *

methods = ["mixed", "fomaml", "reptile", "maml"]
folder = output_folder("step8_cost")
iterations = 6

if len(sys.argv) > 1:                      # child process: measure one method
    import step4_train_methods as s4
    torch.set_num_threads(1)
    method = sys.argv[1]
    torch.manual_seed(0); np.random.seed(0)
    cheetah = MassCheetah(seed=0)
    sim_time = [0.0]
    original = cheetah.collect

    def timed_collect(*a, **k):            # count the time spent simulating the robot
        t = time.time(); out = original(*a, **k); sim_time[0] += time.time() - t; return out
    cheetah.collect = timed_collect
    policy = Policy()
    gen = s4.trainers[method](cheetah, policy, iterations + 1)
    next(gen)                              # warm-up iteration (not timed)
    sim_time[0] = 0.0
    start = time.time()
    for _ in gen:
        pass
    total = (time.time() - start) / iterations
    sim = sim_time[0] / iterations
    print(json.dumps({"method": method, "runs_per_iteration": s4.runs_per_iteration(method),
                      "seconds_per_iteration": total, "simulation_seconds": sim,
                      "learning_seconds": total - sim,
                      "peak_memory_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024}))
    sys.exit()

rows = []
for method in methods:
    out = subprocess.run([sys.executable, __file__, method], capture_output=True, text=True).stdout
    r = json.loads([l for l in out.splitlines() if l.startswith("{")][-1])
    per_1000 = r["seconds_per_iteration"] / r["runs_per_iteration"] * 1000
    learn_1000 = r["learning_seconds"] / r["runs_per_iteration"] * 1000
    rows.append([method, r["runs_per_iteration"], round(r["seconds_per_iteration"], 2), round(r["simulation_seconds"], 2),
                 round(r["learning_seconds"], 3), round(per_1000, 1), round(learn_1000, 2), round(r["peak_memory_mb"], 1)])
    print(rows[-1])
save_csv(f"{folder}/cost.csv", ["method", "robot_runs_per_iteration", "seconds_per_iteration", "simulation_seconds",
                                "learning_seconds", "seconds_per_1000_runs", "learning_seconds_per_1000_runs",
                                "peak_memory_mb"], rows)
print("Saved to:", folder)
