# Fixed vs Adaptive Optimizers (CIFAR-10)

This is a personal project to compare fixed learning-rate optimizers (SGD with a step scheduler) against adaptive optimizers (AdamW with cosine annealing) on CIFAR-10. The goal is to see how accuracy changes as the training set size increases.

I also referenced an article I wrote while putting this together; the draft is included in [Article.pdf](Article.pdf).

## What this project does

- Trains a small CNN on CIFAR-10.
- Compares two optimizer setups:
  - **Adaptive:** AdamW + cosine annealing LR
  - **Fixed:** SGD + step LR
- Runs multiple seeds for each dataset size.
- Reports mean accuracy and 95% confidence intervals.
- Reports **PGR %** (percent gain relative to fixed) as:
  $$\text{PGR} = \frac{\text{Adaptive} - \text{Fixed}}{\max(\text{Fixed}, 10^{-8})} \times 100$$

## Files

- [config.py](config.py): Device selection (CPU/CUDA/MPS), AMP setup for MPS, and global seeding.
- [model.py](model.py): Small CNN used for the experiments.
- [optimizer.py](optimizer.py): Builds optimizers and LR schedulers for adaptive vs fixed modes.
- [train.py](train.py): Training loop and accuracy evaluation.
- [utils.py](utils.py): CIFAR-10 download, stratified sampling, and data loaders.
- [experiments.py](experiments.py): Runs experiments over dataset sizes and prints a results table.
- [run.py](run.py): Entry point to run the default experiment grid.

## Requirements

- Python 3.10+
- PyTorch
- torchvision
- numpy

If you are on macOS with Apple Silicon, MPS will be used automatically when available.

## How to run

1. Install dependencies.
2. Run the experiment:

```bash
python run.py
```

The script downloads CIFAR-10 into `./data` (if not already present), then runs the default grid:

- Sizes: 1,000 / 10,000 / 50,000
- Seeds: 0, 1, 2
- Epochs: 10

Output is printed as a table like:

```
| Size  | Epochs | Adaptive Acc (±95% CI) | Fixed Acc (±95% CI) |  PGR % (±95% CI) |
| 1000  |   10   |  xx.xx ± x.xx          |  yy.yy ± y.yy       |  zz.zz ± z.zz    |
```

## Method (more technical)

- Model: 2-layer CNN with max-pooling and two fully connected layers.
- Input: CIFAR-10 RGB images (3x32x32) with `ToTensor()` only.
- Batch size: 128 for training, 256 for test evaluation.
- Optimizers:
  - Adaptive: AdamW with `lr=3e-4` and cosine annealing over `epochs`.
  - Fixed: SGD with `lr=0.1`, momentum `0.9`, and step LR at `epochs//2` with `gamma=0.1`.
- Metric: Top-1 accuracy on the CIFAR-10 test set.

## Reproducibility

- Global seeding is applied for Python, NumPy, and PyTorch for each run.
- Stratified sampling ensures class balance when using smaller subsets.
- Device is auto-selected (MPS/CUDA/CPU). Mixed precision is used only on MPS.

## Notes

- Stratified sampling is used so each class is equally represented in smaller subsets.
- The CNN is intentionally small to keep training quick.
- AMP is enabled only for MPS because it is currently the most stable path for mixed precision in this setup.

## Possible next steps

- Add more optimizers (e.g., RMSProp, Adam, Adagrad).
- Track runtime in addition to accuracy.
- Log results to a CSV for easier plotting.
- Add a simple plot script to visualize accuracy vs. dataset size.
