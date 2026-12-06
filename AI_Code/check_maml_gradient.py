# check_maml_gradient.py  -  implementation check for full (second-order) MAML.
# 1) compares the autograd meta-gradient with a finite-difference estimate (they should agree)
# 2) measures how different the first-order (FOMAML) gradient is from the full MAML gradient
import numpy as np
import torch
from common import *
from step4_train_methods import functional_loss

torch.manual_seed(0)
np.random.seed(0)
torch.set_default_dtype(torch.float64)
cheetah = MassCheetah(seed=0)
policy = Policy().double()
mass = 1.5
before = cheetah.collect(policy.float(), mass, trajectories_per_step); policy.double()
after = cheetah.collect(policy.float(), mass, trajectories_per_step); policy.double()
before = {k: v.astype(np.float64) for k, v in before.items()}
after = {k: v.astype(np.float64) for k, v in after.items()}
names = [n for n, _ in policy.named_parameters()]


def meta_loss(params, create_graph=True):
    g = torch.autograd.grad(functional_loss(policy, params, before), list(params.values()), create_graph=create_graph)
    adapted = {n: params[n] - inner_lr * gi for n, gi in zip(names, g)}
    return functional_loss(policy, adapted, after), adapted


params = {n: p.detach().clone().requires_grad_(True) for n, p in policy.named_parameters()}
loss, adapted = meta_loss(params)
maml_grad = torch.autograd.grad(loss, list(params.values()))
# first-order: gradient at the adapted weights, treated as if it were the gradient at the start weights
adapted_detached = {n: v.detach().requires_grad_(True) for n, v in adapted.items()}
fo_grad = torch.autograd.grad(functional_loss(policy, adapted_detached, after), list(adapted_detached.values()))

flat = lambda gs: torch.cat([g.reshape(-1) for g in gs])
gm, gf = flat(maml_grad), flat(fo_grad)
rows = []
for trial in range(3):
    direction = [torch.randn_like(p) for p in params.values()]
    d = flat(direction); d = d / d.norm()
    offs = 0; unit = {}
    for n, p in params.items():
        unit[n] = d[offs:offs + p.numel()].reshape(p.shape); offs += p.numel()
    h = 1e-4
    plus = meta_loss({n: (params[n] + h * unit[n]).detach().requires_grad_(True) for n in names})[0].item()
    minus = meta_loss({n: (params[n] - h * unit[n]).detach().requires_grad_(True) for n in names})[0].item()
    fd = (plus - minus) / (2 * h)
    rows.append([trial, float(gm @ d), fd, float(gf @ d)])
    print(f"direction {trial}: autograd MAML {float(gm @ d):+.6f} | finite difference {fd:+.6f} | first-order {float(gf @ d):+.6f}")
cos = float(gm @ gf / (gm.norm() * gf.norm()))
rel = float((gm - gf).norm() / gm.norm())
print(f"cosine(MAML, FOMAML) = {cos:.3f}; relative difference = {rel:.3f}")
folder = output_folder("check_maml_gradient")
save_csv(f"{folder}/gradient_check.csv", ["direction", "maml_autograd", "finite_difference", "first_order"], rows)
save_csv(f"{folder}/maml_vs_fomaml.csv", ["cosine_similarity", "relative_difference"], [[round(cos, 4), round(rel, 4)]])
