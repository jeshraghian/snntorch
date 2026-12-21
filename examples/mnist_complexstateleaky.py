"""Train ComplexStateLeaky on MNIST, treating each image row as a time step.

Run from the repository root with torchvision installed:
    python examples/mnist_complexstateleaky.py
"""

import argparse
import math
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

import snntorch as snn


class RowMNIST(nn.Module):
    def __init__(self, channels=64):
        super().__init__()
        self.encoder = nn.Linear(28, channels)
        self.neuron = snn.ComplexStateLeaky(
            beta=0.9,
            channels=channels,
            omega=torch.linspace(math.pi / 28, math.pi / 2, channels),
            learn_omega=True,
            threshold=0.5,
            init_hidden=True,
        )
        self.readout = nn.Linear(28 * channels, 10)

    def forward(self, images):
        rows = images.squeeze(1).transpose(0, 1)  # (28, batch, 28)
        spikes = self.neuron(self.encoder(rows))
        return self.readout(spikes.transpose(0, 1).flatten(1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--save", type=Path, help="Optional state_dict path")
    args = parser.parse_args()
    torch.manual_seed(210)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = Path(__file__).resolve().parent / "data"

    def loader(train):
        data = datasets.MNIST(
            root, train=train, transform=transforms.ToTensor(), download=True
        )
        return DataLoader(data, batch_size=128, shuffle=train)

    train_loader, test_loader = loader(True), loader(False)
    model = RowMNIST().to(device)
    initial = model.neuron.omega.detach().clone()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(args.epochs):
        model.train()
        loss_sum = 0.0
        for images, labels in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(images.to(device)), labels.to(device))
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(labels)
        mean_loss = loss_sum / len(train_loader.dataset)
        print(f"Epoch {epoch + 1} loss {mean_loss:.4f}")

    model.eval()
    correct = 0
    with torch.no_grad():
        for images, labels in test_loader:
            predictions = model(images.to(device)).argmax(dim=1)
            correct += (predictions.cpu() == labels).sum().item()
        change = (model.neuron.omega - initial).abs()
    print(f"Test accuracy {correct / len(test_loader.dataset):.2%}")
    print(f"Mean absolute change in omega {change.mean().item():.4f} rad/step")
    if args.save:
        torch.save(model.state_dict(), args.save)


if __name__ == "__main__":
    main()
