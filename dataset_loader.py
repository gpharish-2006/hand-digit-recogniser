from torch.utils.data import DataLoader
from torchvision import datasets, transforms 

transform = transforms.Compose([
    transforms.ToTensor()
])

train_data = datasets.MNIST(
    root="data",
    train=True,
    transform=transform,
    download=True
)

test_data = datasets.MNIST(
    root="data",
    train=False,
    transform=transform,
    download=True
)

print(f"Train Data Size: {train_data.data.shape}")
print(f"Test Data Size: {test_data.data.shape}")
print(f"Targets: {train_data.targets}")

loader = {
    "train": DataLoader(
        train_data,
        batch_size=100,
        shuffle=True,
        num_workers=1
    ),
    "test": DataLoader(
        test_data,
        batch_size=100,
        shuffle=True,
        num_workers=1
    )
}