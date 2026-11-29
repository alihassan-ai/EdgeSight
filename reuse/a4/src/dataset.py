"""
Dataset Loading and Preprocessing Utilities for CIFAR-10 and CIFAR-100.
Supports standard augmentation, testing transforms, and variable input resolutions.
"""

import os
import shutil
import torch
from torch.utils.data import DataLoader, Subset
import torchvision
import torchvision.transforms as transforms


CIFAR100_MEAN = (0.5071, 0.4867, 0.4408)
CIFAR100_STD = (0.2675, 0.2565, 0.2761)

CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2023, 0.1994, 0.2010)


def ensure_cifar10_data(target_dir="./data"):
    """
    Ensure CIFAR-10 dataset is available. If present in Assignment 3, copy/symlink to avoid redownloading.
    """
    os.makedirs(target_dir, exist_ok=True)
    target_batches = os.path.join(target_dir, "cifar-10-batches-py")
    if not os.path.exists(target_batches):
        alt_dirs = [
            "/Users/mac/Desktop/Edge/Assignment 3/data/cifar-10-batches-py",
            "../Assignment 3/data/cifar-10-batches-py",
        ]
        for alt in alt_dirs:
            if os.path.exists(alt):
                try:
                    os.symlink(alt, target_batches)
                    print(f"[Dataset] Linked CIFAR-10 from {alt}")
                    break
                except OSError:
                    pass


def get_cifar100_transforms(img_size=32):
    """
    Transforms for CIFAR-100 (Teacher and Student training).
    Supports variable resolution (e.g. 32x32, 28x28, 24x24).
    """
    train_ops = []
    test_ops = []
    if img_size != 32:
        train_ops.append(transforms.Resize((img_size, img_size)))
        test_ops.append(transforms.Resize((img_size, img_size)))

    train_ops.extend([
        transforms.RandomCrop(img_size, padding=max(2, img_size // 8)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(CIFAR100_MEAN, CIFAR100_STD),
    ])

    test_ops.extend([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR100_MEAN, CIFAR100_STD),
    ])

    return transforms.Compose(train_ops), transforms.Compose(test_ops)


def get_cifar10_transforms(img_size=32):
    """
    Transforms for CIFAR-10 (NAS evaluation pipeline).
    """
    train_ops = []
    test_ops = []
    if img_size != 32:
        train_ops.append(transforms.Resize((img_size, img_size)))
        test_ops.append(transforms.Resize((img_size, img_size)))

    train_ops.extend([
        transforms.RandomCrop(img_size, padding=max(2, img_size // 8)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])

    test_ops.extend([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])

    return transforms.Compose(train_ops), transforms.Compose(test_ops)


def get_cifar100_loaders(data_dir="./data", batch_size=128, img_size=32, num_workers=0):
    """
    Returns train and test DataLoaders for CIFAR-100.
    """
    os.makedirs(data_dir, exist_ok=True)
    train_tf, test_tf = get_cifar100_transforms(img_size=img_size)

    train_dataset = torchvision.datasets.CIFAR100(
        root=data_dir, train=True, download=True, transform=train_tf
    )
    test_dataset = torchvision.datasets.CIFAR100(
        root=data_dir, train=False, download=True, transform=test_tf
    )

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=False
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=False
    )

    return train_loader, test_loader


def get_cifar10_loaders(data_dir="./data", batch_size=128, img_size=32, num_workers=0, subset_size=None):
    """
    Returns train and test DataLoaders for CIFAR-10 (used in NAS search candidate evaluation).
    """
    ensure_cifar10_data(data_dir)
    train_tf, test_tf = get_cifar10_transforms(img_size=img_size)

    train_dataset = torchvision.datasets.CIFAR10(
        root=data_dir, train=True, download=True, transform=train_tf
    )
    test_dataset = torchvision.datasets.CIFAR10(
        root=data_dir, train=False, download=True, transform=test_tf
    )

    if subset_size is not None and subset_size < len(train_dataset):
        indices = list(range(subset_size))
        train_dataset = Subset(train_dataset, indices)

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=False
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=False
    )

    return train_loader, test_loader
