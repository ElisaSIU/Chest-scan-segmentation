import torch
from torch import nn
from data import ChestDataset
from torch.utils.data import DataLoader
from train import train
from evaluate import evaluate
from Unet import Unet


if __name__ == "__main__":

    dataset = ChestDataset("BDD/images", "BDD/masks", "train.csv")

    train_loader = DataLoader(
            dataset,
            batch_size=4,
            shuffle=True,
            num_workers=2
        )

    test_loader = DataLoader(
            dataset,
            batch_size=4,
            shuffle=True,
            num_workers=2
        )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = Unet(in_chanels=1, num_classes=4).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

    train(model, train_loader, optimizer, criterion, device)
    loss, accuracy = evaluate(model, test_loader, criterion, device)

    print(loss)
