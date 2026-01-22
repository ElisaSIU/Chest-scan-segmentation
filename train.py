from torch.utils.data import DataLoader
import torch
from torch import nn
from Unet import Unet
from data import ChestDataset



def train(model, dataloader, optimizer, criterion, device, num_epochs=20):
    model.train()
    for epochs in range(num_epochs):
        epoch_loss = 0.0

        for images, masks in dataloader:
            images = images.to(device)
            masks = masks.to(device)

            optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, masks)

            loss.backward()
            optimizer.step()
        
            epoch_loss += loss.item()
        avg_loss = epoch_loss / len(dataloader)
        print(avg_loss)

"""
if __name__ == "__main__":

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = Unet(in_chanels=1, num_classes=4).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

    dataset = ChestDataset("BDD/Images", "BDD/masks", 'train.csv')

    train_loader = DataLoader(
        dataset,
        batch_size=4,
        shuffle=True,
        num_workers=2
    )

    train(model, train_loader, optimizer, criterion, device)
"""