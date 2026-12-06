# step9_gait_check.py  -  does the cheetah really run upright, or does it flip and scrape forward?
# For every trained policy (all seeds) and every test mass, runs one deterministic episode before
# adapting and records: distance travelled, average speed, largest torso tilt, and the share of time
# the torso was tipped more than 1 radian (~57 degrees, i.e. falling over / on its back).
import os
import numpy as np
import torch
from common import *

folder = output_folder("step9_gait_check")
methods = ["mixed", "fomaml", "maml", "reptile", "reptile_tuned"]
rows = []
for method in methods:
    for seed in seeds:
        if not os.path.exists(weights_path(method, seed)):
            continue
        policy = Policy()
        policy.load_state_dict(torch.load(weights_path(method, seed)))
        for mass in test_masses_inside + test_masses_outside:
            env = gym.make("HalfCheetah-v5").unwrapped
            env.model.body_mass[:] *= mass
            env.model.body_inertia[:] *= mass
            mujoco.mj_setConst(env.model, env.data)
            obs, _ = env.reset(seed=500 + seed)
            tilt = []
            for _ in range(episode_length):
                with torch.no_grad():
                    action = policy.distribution(torch.as_tensor(obs, dtype=torch.float32)).mean.numpy()
                obs, _, _, _, _ = env.step(np.clip(action, -1, 1))
                tilt.append(abs(env.data.qpos[2]))
            tilt = np.array(tilt)
            distance = float(env.data.qpos[0])
            rows.append([method, seed, mass, round(distance, 2), round(distance / (episode_length * env.dt), 2),
                         round(float(tilt.max()), 2), round(float(np.mean(tilt > 1.0)), 3)])
save_csv(f"{folder}/gait_check.csv", ["method", "seed", "mass", "distance_m", "speed_m_per_s", "max_tilt_rad",
                                      "time_tipped_over"], rows)
summary = []
for method in methods:
    r = [x for x in rows if x[0] == method]
    if r:
        flipped = sum(1 for x in r if x[6] > 0.05)
        summary.append([method, len(r), flipped, round(np.mean([x[4] for x in r]), 2)])
        print(f"{method:14s}: {flipped} of {len(r)} (seed, mass) tests tipped over; mean speed {summary[-1][3]} m/s")
save_csv(f"{folder}/gait_summary.csv", ["method", "tests", "tests_tipped_over", "mean_speed_m_per_s"], summary)
