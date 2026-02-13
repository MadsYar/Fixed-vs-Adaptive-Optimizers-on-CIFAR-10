import torch
import torch.nn as nn
from config import device, USE_AMP_MPS, autocast

def train_one_epoch(model, loader, opt, sch=None):
    model.train()
    loss_fn = nn.CrossEntropyLoss()
    total_loss = 0.0
    total_count = 0

    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        opt.zero_grad()

        if USE_AMP_MPS and autocast is not None:
            with autocast(device_type="mps", dtype=torch.float16, enabled=True):
                logits = model(xb)
                loss   = loss_fn(logits, yb)
        else:
            logits = model(xb)
            loss   = loss_fn(logits, yb)

        loss.backward()
        opt.step()

        total_loss += loss.item() * yb.size(0)
        total_count += yb.size(0)

    if sch is not None:
        sch.step()

    return total_loss / max(1, total_count)

@torch.no_grad()
def accuracy(model, loader):
    model.eval()
    correct = total = 0
    
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        pred = model(xb).argmax(1)
        correct += (pred == yb).sum().item()
        total   += yb.size(0)
    
    return 100.0 * correct / max(1, total)
