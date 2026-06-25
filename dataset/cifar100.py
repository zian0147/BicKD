from __future__ import print_function

import os
import socket
import numpy as np
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms
from PIL import Image
from operator import itemgetter

"""
mean = {
    'cifar100': (0.5071, 0.4867, 0.4408),
}

std = {
    'cifar100': (0.2675, 0.2565, 0.2761),
}
"""


class DatasetSplit(Dataset):
    """An abstract Dataset class wrapped around Pytorch Dataset class.
    """

    def __init__(self, dataset, idxs, is_instance=False):
        self.dataset = dataset
        self.idxs = [int(i) for i in idxs]
        self.is_instance = is_instance
        self.data = list(itemgetter(*self.idxs)(self.dataset.data))
        self.targets = list(itemgetter(*self.idxs)(self.dataset.targets))

    def __len__(self):
        return len(self.idxs)

    def __getitem__(self, item):
        if self.is_instance:
            img, target, index = self.dataset[self.idxs[item]]
            return img, target, index
        else:
            img, target = self.dataset[self.idxs[item]]
            return img, target


def get_data_folder():
    """
    return server-dependent path to store the data
    """
    PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_folder = os.path.join(PROJECT_ROOT, 'data')

    if not os.path.isdir(data_folder):
        os.makedirs(data_folder)

    return data_folder


class CIFAR100Instance(datasets.CIFAR100):
    """CIFAR100Instance Dataset.
    """

    def __getitem__(self, index):
        if self.train:
            img, target = self.data[index], self.targets[index]
        else:
            img, target = self.data[index], self.targets[index]

        # doing this so that it is consistent with all other datasets
        # to return a PIL Image
        img = Image.fromarray(img)

        if self.transform is not None:
            img = self.transform(img)

        if self.target_transform is not None:
            target = self.target_transform(target)

        return img, target, index


def iid_setting(samples_per_class, dataset, is_instance=False):
    selected_indices = []
    # get dataset labels
    labels = np.array(dataset.targets)
    # sort dataset by target
    np.random.seed(0)
    assert samples_per_class <= 500
    for class_idx in range(100):
        class_indices = np.argwhere(np.array(dataset.targets) == class_idx).flatten()
        np.random.shuffle(class_indices)
        selected_indices.extend(class_indices[:samples_per_class])
    return DatasetSplit(dataset, selected_indices, is_instance)


def get_cifar100_dataloaders(batch_size=128, num_workers=8, is_instance=False, volume=None):
    """
    cifar 100
    """
    data_folder = get_data_folder()

    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)),
    ])
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)),
    ])

    if is_instance:
        if volume is None:
            train_set = CIFAR100Instance(root=data_folder,
                                         download=True,
                                         train=True,
                                         transform=train_transform)
        else:
            samples_per_class = volume // 100
            origin_set = CIFAR100Instance(root=data_folder,
                                          download=True,
                                          train=True,
                                          transform=train_transform)
            train_set = iid_setting(samples_per_class, origin_set, is_instance)
    else:
        if volume is None:
            train_set = datasets.CIFAR100(root=data_folder,
                                          download=True,
                                          train=True,
                                          transform=train_transform)
        else:
            samples_per_class = volume // 100
            origin_set = datasets.CIFAR100(root=data_folder,
                                           download=True,
                                           train=True,
                                           transform=train_transform)
            train_set = iid_setting(samples_per_class, origin_set, is_instance)

    n_data = len(train_set)

    train_loader = DataLoader(train_set,
                              batch_size=batch_size,
                              shuffle=True,
                              num_workers=num_workers)
    test_set = datasets.CIFAR100(root=data_folder,
                                 download=True,
                                 train=False,
                                 transform=test_transform)
    test_loader = DataLoader(test_set,
                             batch_size=int(batch_size / 2),
                             shuffle=False,
                             num_workers=int(num_workers / 2))

    if is_instance:
        return train_loader, test_loader, n_data
    else:
        return train_loader, test_loader


if __name__ == '__main__':
    train_loader, _, n_data = get_cifar100_dataloaders(iid=0, batch_size=64, num_workers=8)
    print(next(iter(train_loader))[3].shape)
    print(n_data)