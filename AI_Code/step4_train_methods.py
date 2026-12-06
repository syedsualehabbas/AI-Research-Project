# step4_train_methods.py  -  trains the three methods that learn from MANY masses:
#   1) "mixed"   : normal REINFORCE on random masses (this is also our domain-randomization baseline)
#   2) "fomaml"  : first-order MAML for RL
#   3) "reptile" : Reptile for RL
# Every method gets the SAME training budget (train_trajectories robot runs), so the comparison is fair.
# If a weights file already exists, that run is skipped, so you can stop and restart safely.
import os
import sys
import time
import argparse
import numpy as np
import torch
from common import *

reptile_inner_steps = 3     # how many adaptation steps Reptile does per task
reptile_lr = 0.5            # how far Reptile moves toward the adapted weights
reptile_inner_lr = inner_lr # step size of Reptile's own practice steps (can differ from the test-time inner_lr)

folder = output_folder("step4_training")


def train_mixed(cheetah, policy, iterations):
    # normal learning: every iteration uses runs from several different masses mixed together
# Pick 5 random masses.
# For each, run the robot 10 times with the current policy, giving 50 runs.
# Combine them into one big batch (combine).
# Compute the policy gradient loss and take one Adam learning step.

    optimizer = torch.optim.Adam(policy.parameters(), lr=outer_lr)
    log = []
    for it in range(1, iterations + 1):
        batches = [cheetah.collect(policy, sample_mass(), trajectories_per_step)
                   for _ in range(tasks_per_iteration)]
        big_batch = combine(batches)
        loss = policy_gradient_loss(policy, big_batch)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        log.append(float(big_batch["rewards"].sum(axis=1).mean()))
        yield it, log[-1]


def train_fomaml(cheetah, policy, iterations):
    # The optimizer adam is the tool that updates the policy's weights.
    optimizer = torch.optim.Adam(policy.parameters(), lr=outer_lr)

    # one pass = one training iteration. We repeat this "iterations" times.
    for it in range(1, iterations + 1):

        # A box of zeros to collect the learning signal (gradient) from every task.
        # It has one zero-filled slot for each weight in the policy.
        total_grads = [torch.zeros_like(p) for p in policy.parameters()]

        # A list to remember how well the robot did on each task.
        scores = []

        # repeat for 5 different masses (tasks_per_iteration = 5).
        for _ in range(tasks_per_iteration):

            # Pick a random mass for this task.
            mass = sample_mass()

            # Make a copy of the brain. We will let the COPY learn,
            # so the original brain stays untouched for now.
            fast = copy.deepcopy(policy)

            # --- INNER STEP: adapt the copy to this mass ---
            # The robot practices 10 times with the original brain,
            # then the copy takes one small learning step from that practice.
            sgd_step(fast, cheetah.collect(policy, mass, trajectories_per_step), inner_lr)

            # --- OUTER STEP: test how good the adapted copy is ---
            # The robot practices 10 more times, this time using the adapted copy.
            after = cheetah.collect(fast, mass, trajectories_per_step)

            # Total reward of each run, averaged over the 10 runs. Saved for printing.
            scores.append(float(after["rewards"].sum(axis=1).mean()))

            # Turn those runs into a loss: a number that says "how should the weights
            # change to make the good runs more likely?"
            loss = policy_gradient_loss(fast, after)

            # The gradient is the direction that would reduce the loss.
            # We compute it for the adapted copy's weights.
            grads = torch.autograd.grad(loss, list(fast.parameters()))

            # First-order trick: pretend this gradient also applies to the ORIGINAL brain.
            # We add this task's gradient into the box, divided by 5 so the box ends up
            # holding the AVERAGE over the 5 tasks.
            for total, g in zip(total_grads, grads):
                total += g / tasks_per_iteration

        # After all 5 tasks: hand the averaged gradient to the original brain...
        for p, g in zip(policy.parameters(), total_grads):
            p.grad = g

        # ...and let Adam update the original weights one step using it.
        optimizer.step()

        # "yield" is like "return", but the function keeps going afterwards.
        # It hands back the iteration number and the average score so the main
        # program can print progress and record it, then it continues to the next iteration.
        yield it, float(np.mean(scores))


def functional_loss(policy, params, batch):
    # the same policy-gradient loss, but computed with weights given as a dict (so we can
    # differentiate THROUGH an adaptation step - needed for full, second-order MAML)
    advantage = torch.as_tensor(advantages(batch))
    obs = torch.as_tensor(batch["obs"])
    actions = torch.as_tensor(batch["actions"])
    body = {k[len("body."):]: v for k, v in params.items() if k.startswith("body.")}
    mean = torch.func.functional_call(policy.body, body, (obs,))
    dist = torch.distributions.Normal(mean, params["log_std"].exp())
    return -(dist.log_prob(actions).sum(dim=-1) * advantage).mean()


def train_maml(cheetah, policy, iterations):
    # full MAML (Finn et al. 2017): the outer gradient goes THROUGH the inner adaptation step,
    # which needs second derivatives (create_graph=True). Same robot runs per iteration as FOMAML.
    optimizer = torch.optim.Adam(policy.parameters(), lr=outer_lr)
    names = [n for n, _ in policy.named_parameters()]
    for it in range(1, iterations + 1):
        optimizer.zero_grad()
        scores = []
        for _ in range(tasks_per_iteration):
            mass = sample_mass()
            params = dict(policy.named_parameters())
            # inner step, keeping the graph so we can differentiate through it
            before = cheetah.collect(policy, mass, trajectories_per_step)
            grads = torch.autograd.grad(functional_loss(policy, params, before), list(params.values()),
                                        create_graph=True)
            adapted = {n: params[n] - inner_lr * g for n, g in zip(names, grads)}
            # run the adapted policy on the same task
            fast = copy.deepcopy(policy)
            with torch.no_grad():
                for n, p in fast.named_parameters():
                    p.copy_(adapted[n])
            after = cheetah.collect(fast, mass, trajectories_per_step)
            scores.append(float(after["rewards"].sum(axis=1).mean()))
            # outer loss of the ADAPTED weights, back-propagated to the ORIGINAL weights
            (functional_loss(policy, adapted, after) / tasks_per_iteration).backward()
        optimizer.step()
        yield it, float(np.mean(scores))


def train_reptile(cheetah, policy, iterations):

    # one pass = one training iteration. Repeat "iterations" times.
    for it in range(1, iterations + 1):

        # A box of zeros to collect how far the copies move from the original brain.
        # One zero-filled slot for every weight in the policy.
        total_move = [torch.zeros_like(p) for p in policy.parameters()]

        # A list to remember how well the robot did on each task (for printing progress).
        scores = []

        # TASK LOOP: repeat for 5 different masses (tasks_per_iteration = 5).
        for _ in range(tasks_per_iteration):

            # Pick a random mass for this task.
            mass = sample_mass()

            # Make a copy of the brain. The COPY will train on this mass,
            # and the original stays untouched for now.
            fast = copy.deepcopy(policy)

            # PRACTICE LOOP: train the copy for 3 rounds (reptile_inner_steps = 3).
            for _ in range(reptile_inner_steps):
                # The robot practices 10 times using the copy...
                batch = cheetah.collect(fast, mass, trajectories_per_step)
                # ...and the copy learns a little from that practice.
                sgd_step(fast, batch, reptile_inner_lr)

            # Save the average score of the LAST practice round, for progress printing.
            scores.append(float(batch["rewards"].sum(axis=1).mean()))

            # Measure how far the trained copy moved away from the original brain.
            # (copy's weights - original weights), divided by 5 so the box ends up
            # holding the AVERAGE move over the 5 tasks.
            # .detach() just means "use the plain numbers, don't track gradients".
            for move, f, p in zip(total_move, fast.parameters(), policy.parameters()):
                move += (f.detach() - p.detach()) / tasks_per_iteration

        # After all 5 tasks: move the ORIGINAL brain toward where the copies ended up.
        # torch.no_grad() means "we are editing weights directly, not learning by gradient".
        with torch.no_grad():
            for p, move in zip(policy.parameters(), total_move):
                # Take 50% (reptile_lr = 0.5) of the average move.
                p += reptile_lr * move

        # "yield" hands back the iteration number and the average score so the
        # main program can print progress, and then the function carries on
        # with the next iteration.
        yield it, float(np.mean(scores))


def runs_per_iteration(method):
    # robot runs used per iteration, so we can give every method the same total budget
    return {"mixed": tasks_per_iteration * trajectories_per_step,
            "fomaml": tasks_per_iteration * 2 * trajectories_per_step,
            "maml": tasks_per_iteration * 2 * trajectories_per_step,
            "reptile": tasks_per_iteration * reptile_inner_steps * trajectories_per_step}[method]


trainers = {"mixed": train_mixed, "fomaml": train_fomaml, "reptile": train_reptile, "maml": train_maml}


def train_one(method, seed, name=None, curve_folder=folder):
    # trains one method with one seed and saves its weights + training curve
    name = name or method
    path = weights_path(name, seed)
    if os.path.exists(path):
        print(f"[skip] {name} seed {seed} already trained")
        return
    torch.manual_seed(seed)
    np.random.seed(seed)
    cheetah = MassCheetah(seed=seed)
    policy = Policy()
    iterations = train_trajectories // runs_per_iteration(method)
    print(f"\n=== training {name}, seed {seed}: {iterations} iterations ===")
    rows, start = [], time.time()
    for it, score in trainers[method](cheetah, policy, iterations):
        rows.append([it, it * runs_per_iteration(method), round(score, 2), round(time.time() - start, 1)])
        if it % 10 == 0:
            print(f"iteration {it:4d} | return {score:8.1f} | time {time.time() - start:5.0f}s", flush=True)
    torch.save(policy.state_dict(), path)
    save_csv(f"{curve_folder}/curve_{name}_seed{seed}.csv", ["iteration", "robot_runs_used", "return", "seconds"], rows)
    # training cost: wall-clock time and peak memory of this process
    import resource
    seconds = time.time() - start
    peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    save_csv(f"{curve_folder}/cost_{name}_seed{seed}.csv",
             ["method", "seed", "iterations", "total_seconds", "seconds_per_iteration", "peak_memory_mb"],
             [[name, seed, iterations, round(seconds, 1), round(seconds / iterations, 3), round(peak_mb, 1)]])


if __name__ == "__main__":
    # run everything:            python step4_train_methods.py
    # run one method / seed:     python step4_train_methods.py --method reptile --seed 2
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=list(trainers), default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)     # lets several trainings run side by side, one per CPU core
    if not args.plot_only:
        for seed in ([args.seed] if args.seed is not None else seeds):
            for method in ([args.method] if args.method else trainers):
                train_one(method, seed)
        if args.method or args.seed is not None:
            sys.exit()

    # training curves: one picture, one line per method (mean over seeds)
    plt.figure(figsize=(7, 4.5))
    for method in trainers:
        curves = []
        for seed in seeds:
            file = f"{folder}/curve_{method}_seed{seed}.csv"
            if os.path.exists(file):
                data = np.loadtxt(file, delimiter=",", skiprows=1)
                curves.append(data)
        if curves:
            n = min(len(c) for c in curves)
            used = curves[0][:n, 1]
            avg = np.mean([c[:n, 2] for c in curves], axis=0)
            smooth = np.convolve(avg, np.ones(5) / 5, mode="same") if n >= 5 else avg
            plt.plot(used, smooth, label=method)
    plt.xlabel("Robot runs used for training")
    plt.ylabel("Return during training")
    plt.title("Training curves (fomaml and reptile show return AFTER adapting)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{folder}/training_curves.png", dpi=150)
    print("Saved to:", folder)
