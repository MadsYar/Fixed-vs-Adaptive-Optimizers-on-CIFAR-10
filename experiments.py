import numpy as np

from model import SmallCNN
from train import train_one_epoch, accuracy
from optimizer import build_opt_sched
from utils import make_loader
from config import device, set_global_seed

def mean_ci(xs):
    xs = np.array(xs, dtype=float)
    m  = xs.mean()
    se = xs.std(ddof=1) / np.sqrt(len(xs))
    return m, 1.96 * se

def run_once(train_loader, mode, epochs=10, test_loader=None):
    model = SmallCNN().to(device)
    opt, sch = build_opt_sched(model.parameters(), mode, epochs)
    
    for _ in range(epochs):
        train_one_epoch(model, train_loader, opt, sch)

    return accuracy(model, test_loader)

def run_grid_over_sizes(train_ds, test_loader, sizes=(1000,10000,50000), seeds=(0,1,2), epochs=10):
    print("| Size  | Epochs | Adaptive Acc (±95% CI) | Fixed Acc (±95% CI) |  PGR % (±95% CI) |")

    for n in sizes:
        adapt, fixed, pgr = [], [], []
        for s in seeds:
            set_global_seed(s)
            loader = make_loader(train_ds, n, seed=s)
            a = run_once(loader, "adaptive", epochs, test_loader)
            f = run_once(loader, "fixed",    epochs, test_loader)
            p = (a - f) / max(f, 1e-8) * 100.0
            adapt.append(a); fixed.append(f); pgr.append(p)

        a_m, a_ci = mean_ci(adapt)
        f_m, f_ci = mean_ci(fixed)
        p_m, p_ci = mean_ci(pgr)

        print(f"| {n:<5} | {epochs:^6} | {a_m:6.2f} ± {a_ci:4.2f}         | {f_m:6.2f} ± {f_ci:4.2f}       | {p_m:7.2f} ± {p_ci:4.2f}  |")
