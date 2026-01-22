import torchvision
import torch
from torch.utils.data import Dataset
import pandas as pd
import numpy as np
import os
from torch.nn.functional import normalize

labels_map = {
    0: "Fond",
    1: "Poumons",
    2: "Coeur",
    3: "Trachée",
}

class RgbToLabels:
    def __init__(self, mask):
        self.mask = mask  # [3, H, W]

    def transform(self):
        H, W = self.mask.shape[1:]
        labels = torch.zeros((H, W), dtype=torch.long)

        labels[self.mask[2] != 0] = 1  # Bleu -> Poumons
        labels[self.mask[1] != 0] = 2  # Vert -> Coeur
        labels[self.mask[0] != 0] = 3  # Rouge -> Trachée

        return labels
                      

class ChestDataset(Dataset):
    def __init__(self, im_dir, mask_dir, csv_file):
        self.img_dir = im_dir
        self.mask_dir = mask_dir
        self.im_mask_names = pd.read_csv(csv_file, sep=",", nrows=1120)

    def __len__(self):
        return len(self.im_mask_names)

    def __getitem__(self, idx):
        img_path = os.path.join(self.img_dir, self.im_mask_names.iloc[idx, 0])
        image = torchvision.io.decode_image(img_path)
        image = image.to(torch.float)
        image = normalize(image)
        mask_path = os.path.join(self.mask_dir, self.im_mask_names.iloc[idx, 1])
        mask = torchvision.io.decode_image(mask_path)
        rgb_im = RgbToLabels(mask)
        mask_labels = rgb_im.transform()
        return (image, mask_labels)

"""
ds = ChestDataset("BDD/images", "BDD/masks", "train.csv")
img, mask = ds[0]

print(img.shape, img.dtype, img.min(), img.max())
print(mask.shape, mask.dtype, mask.unique())
"""

