import re
import numpy as np
import torch

from pathlib import Path
from collections import Counter
from PIL import ImageOps
from datasets import load_dataset, Image
from sklearn.model_selection import GroupShuffleSplit
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader


def extract_patient_ids(dataset):

    raw = dataset.cast_column(
        "image", Image(decode=False)
    )

    patient_ids = []

    for item in raw["image"]:

        filename = Path(item["path"]).name

        match = re.search(
            r"(CNV|DME|DRUSEN|NORMAL)-(\d+)-(\d+)\.(jpg|jpeg|png)",
            filename,
            re.IGNORECASE
        )

        if match is None:
            raise ValueError(filename)

        patient_ids.append(match.group(2))

    return patient_ids


def resize_with_padding(image):

    return ImageOps.pad(
        image, (224, 224), color=0
    )


class OCTDataset(Dataset):

    def __init__(self, dataset, transform):

        self.dataset = dataset
        self.transform = transform

    def __len__(self):

        return len(self.dataset)

    def __getitem__(self, idx):

        item = self.dataset[idx]

        return (
            self.transform(item["image"]),
            item["label"]
        )


def prepare_data(batch_size=32):

    ds = load_dataset(
        "zacharielegault/Kermany2017-OCT"
    )

    train_data = ds["train"]
    test_data = ds["test"]

    patient_ids = extract_patient_ids(train_data)

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.2,
        random_state=42
    )

    train_idx, val_idx = next(
        splitter.split(
            np.arange(len(train_data)),
            groups=patient_ids
        )
    )

    train_split = train_data.select(
        train_idx.tolist()
    )

    val_split = train_data.select(
        val_idx.tolist()
    )

    # Verify dataset sizes and patient separation
    assert len(train_split) == 85447
    assert len(val_split) == 22862
    assert len(test_data) == 1000

    train_patients = {
        patient_ids[i] for i in train_idx
    }

    val_patients = {
        patient_ids[i] for i in val_idx
    }

    test_patients = set(
        extract_patient_ids(test_data)
    )

    assert train_patients.isdisjoint(val_patients)
    assert train_patients.isdisjoint(test_patients)
    assert val_patients.isdisjoint(test_patients)

    normalization = transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )

    train_transform = transforms.Compose([
        transforms.Grayscale(3),
        transforms.Lambda(resize_with_padding),
        transforms.RandomRotation(10),
        transforms.RandomHorizontalFlip(p=0.3),
        transforms.ToTensor(),
        normalization
    ])

    eval_transform = transforms.Compose([
        transforms.Grayscale(3),
        transforms.Lambda(resize_with_padding),
        transforms.ToTensor(),
        normalization
    ])

    train_dataset = OCTDataset(
        train_split, train_transform
    )

    val_dataset = OCTDataset(
        val_split, eval_transform
    )

    test_dataset = OCTDataset(
        test_data, eval_transform
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )

    counts = Counter(train_split["label"])

    class_weights = torch.tensor([
        len(train_split) / (4 * counts[i])
        for i in range(4)
    ], dtype=torch.float32)

    return (
        train_loader,
        val_loader,
        test_loader,
        class_weights
    )