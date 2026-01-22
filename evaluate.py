import torch
from torch import nn
from Unet import Unet


def evaluate(model, dataloader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, masks in dataloader:
        images = images.to(device)
        masks = masks.to(device)

        outputs = model(images)
        loss = criterion(outputs, masks)

        running_loss += loss.item()
        preds = outputs.argmax(dim=1)
        correct += (preds == masks).sum().item()
        total += masks.size(0)

    accuracy = correct / total
    return running_loss / len(dataloader), accuracy
    

"""
if __name__ == "__main__":

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = Unet(in_chanels=1, num_classes=4).to(device)
    criterion = nn.CrossEntropyLoss()
"""
