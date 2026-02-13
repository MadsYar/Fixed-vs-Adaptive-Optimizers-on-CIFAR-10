import os
import torch
import numpy as np
from torchvision import datasets, transforms
from torch.utils.data import Subset, DataLoader

def download_cifar(root="./data", train=True):
    tfm = transforms.Compose([transforms.ToTensor()])
    
    cifar_path = os.path.join(root, "cifar-10-batches-py")
    already = os.path.exists(cifar_path)
    
    return datasets.CIFAR10(
        root=root, train=train, download=not already, transform=tfm
    )

def stratified_indices(labels, n, seed=0, num_classes=10):
    g = torch.Generator().manual_seed(seed)
    labels = torch.tensor(labels)
    per = n // num_classes
    idx = []
    
    for c in range(num_classes):
        ids = (labels == c).nonzero(as_tuple=True)[0]
        sel = ids[torch.randperm(len(ids), generator=g)[:per]]
        idx.append(sel)
    
    return torch.cat(idx).tolist()

def make_loader(ds, n, seed=0, batch_size=128):
    idx = stratified_indices(ds.targets, n, seed)
    return DataLoader(
        Subset(ds, idx),
        batch_size=batch_size,
        shuffle=True,
        num_workers=4,
        persistent_workers=True
    )
