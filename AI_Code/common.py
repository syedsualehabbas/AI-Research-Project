# common.py  -  shared code used by every step. You do NOT run this file directly.
import os
import copy
import csv
import numpy as np
import torch
import torch.nn as nn
import gymnasium as gym
import mujoco
import matplotlib
matplotlib.use("Agg")            # lets us save graphs to files without opening windows
import matplotlib.pyplot as plt

# ======================= SETTINGS (shared by all steps) =======================
episode_length = 200                  # steps per robot run (default is 1000, we use less to be fast)
train_mass_range = (0.5, 2.0)         # during training, body mass is multiplied by a number in this range
test_masses_inside = [0.7, 1.3, 1.8]  # new masses INSIDE the training range (never seen exactly)
test_masses_outside = [2.5, 3.5]      # masses OUTSIDE the training range (out-of-distribution)
trajectories_per_step = 10            # K: robot runs used for ONE adaptation step
inner_lr = 0.1                        # step size of one adaptation step (0.05 to 0.5 all work, 2.0 breaks)
test_adapt_steps = 3                  # we test adaptation with 0, 1, 2, 3 steps
discount = 0.99                       # how much future reward counts
posture_penalty = 2.0                 # punishes tipping over / running on the back (0 = original reward)
posture_free_angle = 0.5              # torso tilt (radians) allowed with no penalty, about 29 degrees
outer_lr = 0.001                      # step size (Adam) used when training the starting weights (0.003 was unstable)
tasks_per_iteration = 5               # how many different masses per training iteration
train_trajectories = 20000            # training budget (robot runs) given to EVERY method
seeds = [0, 1, 2, 3, 4]               # 5 independent runs per method

# ==============================================================================

here = os.path.dirname(os.path.abspath(__file__))


def output_folder(name):
    # makes results/<name> next to the code and returns its path
    path = os.path.join(here, "results", name)
    os.makedirs(path, exist_ok=True)
    return path


def save_csv(path, header, rows):
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def sample_mass():
    return np.random.uniform(*train_mass_range)


# ---------- the policy: a small neural network that controls the robot ----------
class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(17, 64), nn.Tanh(),
            nn.Linear(64, 64), nn.Tanh(),
            nn.Linear(64, 6),
        )
        self.log_std = nn.Parameter(torch.full((6,), -0.5))   # how random the actions are

    def distribution(self, obs):
        return torch.distributions.Normal(self.body(obs), self.log_std.exp())


# ---------- the robot: HalfCheetah whose body mass we can change ----------
def posture_cost(torso_angle):
    # HalfCheetah's own reward only pays for forward speed, so a policy can "win" by flipping onto its
    # back and scraping forward. This term is zero while the torso tilts less than posture_free_angle
    # and grows smoothly as it tips further (largest when upside down). Same for every method.
    tilt = 1.0 - np.cos(torso_angle)
    return posture_penalty * max(0.0, tilt - (1.0 - np.cos(posture_free_angle)))


class MassCheetah:
    def __init__(self, seed=0):
        self.env = gym.make("HalfCheetah-v5")
        self.env.reset(seed=seed)
        self.model = self.env.unwrapped.model
        self.data = self.env.unwrapped.data
        self.base_mass = self.model.body_mass.copy()       # remember the normal values
        self.base_inertia = self.model.body_inertia.copy()
        self.copies = []                                    # extra robots for side-by-side runs

    def set_mass(self, scale):
        # scale = 1.0 is the normal robot, 2.0 is twice as heavy
        self.model.body_mass[:] = self.base_mass * scale
        self.model.body_inertia[:] = self.base_inertia * scale
        mujoco.mj_setConst(self.model, self.data)           # tell the physics engine about the change

    def total_mass(self):
        return float(self.model.body_mass.sum())

    def _copies(self, how_many):
        # extra copies of the robot so that many runs can happen side by side (much faster:
        # the policy network is called once per time step for ALL runs instead of once per run)
        while len(self.copies) < how_many:
            env = gym.make("HalfCheetah-v5").unwrapped
            env.reset(seed=int(np.random.randint(1 << 30)))
            self.copies.append(env)
        return self.copies[:how_many]

    def collect(self, policy, scale, how_many, explore=True):
        # run the robot 'how_many' times (side by side) and record everything that happened
        self.set_mass(scale)
        envs = self._copies(how_many)
        for env in envs:
            env.model.body_mass[:] = self.model.body_mass
            env.model.body_inertia[:] = self.model.body_inertia
            mujoco.mj_setConst(env.model, env.data)
        obs = np.array([env.reset()[0] for env in envs], dtype=np.float32)
        all_obs, all_actions, all_rewards = [], [], []
        for _ in range(episode_length):
            with torch.no_grad():
                dist = policy.distribution(torch.as_tensor(obs))
                action = (dist.sample() if explore else dist.mean).numpy()
            rewards, next_obs = [], []
            for env, a in zip(envs, action):
                o, r, _, _, _ = env.step(np.clip(a, -1, 1))
                r -= posture_cost(env.data.qpos[2])
                next_obs.append(o)
                rewards.append(r)
            all_obs.append(obs)
            all_actions.append(action)
            all_rewards.append(rewards)
            obs = np.array(next_obs, dtype=np.float32)
        # arrays are (runs, steps, ...) like before
        return {"obs": np.array(all_obs, dtype=np.float32).swapaxes(0, 1),
                "actions": np.array(all_actions, dtype=np.float32).swapaxes(0, 1),
                "rewards": np.array(all_rewards, dtype=np.float32).swapaxes(0, 1)}

    def average_return(self, policy, scale, episodes=10):
        # total reward of the policy (no random exploration), averaged over a few runs
        batch = self.collect(policy, scale, episodes, explore=False)
        return float(batch["rewards"].sum(axis=1).mean())


def combine(batches):
    # glue several batches together into one big batch
    return {key: np.concatenate([b[key] for b in batches], axis=0) for key in batches[0]}


# ---------- policy gradient (REINFORCE with a baseline) ----------
use_baseline = True      # False = the old version (time-step average as baseline, as in our first runs)
gae_lambda = 1.0         # 1.0 = plain reward-to-go with the baseline subtracted (as in the MAML paper)


def baseline_features(obs):
    # the "linear feature baseline" used in the MAML paper (Finn et al. 2017):
    # a straight-line guess of the future reward from the robot's state and the time step
    runs, steps, _ = obs.shape
    o = np.clip(obs, -10, 10)
    t = np.tile(np.arange(steps, dtype=np.float32) / 100.0, (runs, 1))[..., None]
    return np.concatenate([o, o ** 2, t, t ** 2, t ** 3, np.ones_like(t)], axis=-1)


def fit_baseline(obs, targets):
    # least squares fit (with a little regularisation so it never blows up)
    X = baseline_features(obs).reshape(-1, 2 * obs.shape[-1] + 4).astype(np.float64)
    y = targets.reshape(-1).astype(np.float64)
    w = np.linalg.solve(X.T @ X + 1e-5 * np.eye(X.shape[1]), X.T @ y)
    return (X @ w).reshape(targets.shape).astype(np.float32)


def advantages(batch):
    rewards = batch["rewards"]                     # shape: (runs, steps)
    runs, steps = rewards.shape
    # reward-to-go: how much reward the robot collected from each step onward
    reward_to_go = np.zeros_like(rewards)
    running = np.zeros(runs, dtype=np.float32)
    for t in reversed(range(steps)):
        running = rewards[:, t] + discount * running
        reward_to_go[:, t] = running
    if not use_baseline:
        # advantage: was this better or worse than average at the same time step?
        advantage = reward_to_go - reward_to_go.mean(axis=0)
    else:
        # advantage from the fitted baseline, smoothed with GAE (Schulman et al. 2016)
        value = fit_baseline(batch["obs"], reward_to_go)
        next_value = np.concatenate([value[:, 1:], np.zeros((runs, 1), np.float32)], axis=1)
        delta = rewards + discount * next_value - value
        advantage = np.zeros_like(rewards)
        running = np.zeros(runs, dtype=np.float32)
        for t in reversed(range(steps)):
            running = delta[:, t] + discount * gae_lambda * running
            advantage[:, t] = running
    return (advantage - advantage.mean()) / (advantage.std() + 1e-8)


def policy_gradient_loss(policy, batch):
    advantage = advantages(batch)
    obs = torch.as_tensor(batch["obs"])
    actions = torch.as_tensor(batch["actions"])
    log_prob = policy.distribution(obs).log_prob(actions).sum(dim=-1)
    return -(log_prob * torch.as_tensor(advantage)).mean()


def sgd_step(policy, batch, lr):
    # one plain gradient step on the policy (used for adaptation)
    loss = policy_gradient_loss(policy, batch)
    grads = torch.autograd.grad(loss, list(policy.parameters()))
    with torch.no_grad():
        for p, g in zip(policy.parameters(), grads):
            p -= lr * g


def adapt_and_measure(cheetah, start_policy, scale, steps=test_adapt_steps):
    # adapt step by step to a new mass; return the robot's score after 0, 1, 2, ... steps
    policy = copy.deepcopy(start_policy)
    scores = [cheetah.average_return(policy, scale)]
    for _ in range(steps):
        batch = cheetah.collect(policy, scale, trajectories_per_step)   # robot practices
        sgd_step(policy, batch, inner_lr)                               # robot learns a bit
        scores.append(cheetah.average_return(policy, scale))
    return scores


def weights_path(method, seed):
    folder = output_folder("weights")
    return os.path.join(folder, f"{method}_seed{seed}.pt")
