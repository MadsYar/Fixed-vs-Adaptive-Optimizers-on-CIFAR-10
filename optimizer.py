import torch.optim as optim
import torch.optim.lr_scheduler as lrs

def build_opt_sched(params, mode, epochs):
    if mode == "adaptive":
        opt = optim.AdamW(params, lr=3e-4)
        sch = lrs.CosineAnnealingLR(opt, T_max=epochs)
    else:
        opt = optim.SGD(params, lr=0.1, momentum=0.9)
        sch = lrs.StepLR(opt, step_size=max(1, epochs//2), gamma=0.1)
    
    return opt, sch
