from utils import download_cifar
from torch.utils.data import DataLoader
from experiments import run_grid_over_sizes

def main():
    train_dataset = download_cifar(train=True)
    test_dataset  = download_cifar(train=False)

    test_loader = DataLoader(test_dataset, batch_size=256, shuffle=False)

    # Default experiment setup
    run_grid_over_sizes(
        train_dataset,
        test_loader,
        sizes=(1000, 10000, 50000),
        seeds=(0,1,2),
        epochs=10
    )

if __name__ == "__main__":
    main()
