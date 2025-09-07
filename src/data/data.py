import os
import pickle

import torch
import torchvision
from torch.utils.data import DataLoader
from torchvision import transforms

from src.robustbench.data import load_cifar10c, load_cifar100c
from .CustomCifarC_Dataset import CustomCifarC_Dataset
from .Dataset_Idx import Dataset_Idx
from .selectedRotateImageFolder import SelectedRotateImageFolder
# normalization
normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

# train
tr_transforms = transforms.Compose([transforms.RandomResizedCrop(224),
                                    transforms.RandomHorizontalFlip(),
                                    # transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.2),
                                    transforms.ToTensor(),
                                    normalize])
# test
te_transforms = transforms.Compose([transforms.Resize(256),
                                    transforms.CenterCrop(224),
                                    transforms.ToTensor(),
                                    normalize])

def get_transform(dataset_name, adaptation, num_augment = 1):
    if "cifar" in dataset_name:
        transform = transforms.Compose([transforms.ToTensor()])
    elif "imagenet_c" in dataset_name:
        # note that ImageNet-C is already resized an centre cropped
        transform = transforms.Compose([transforms.CenterCrop(224),
                                            transforms.ToTensor(),
                                            normalize])
    else:
        # use classical ImageNet transformation procedure
        transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            normalize
        ])
    return transform

def load_imagenet_c(root, corruption, transforms, level = 5, batch_size = 64, workers = 4, ckpt = None):
    assert os.path.exists(root), f"Path {root} does not exit"
    assert corruption in ['brightness', 'contrast', 'defocus_blur', 'elastic_transform', 'fog', 'frost',
                          'gaussian_blur', 'gaussian_noise', 'glass_blur', 'impulse_noise', 'jpeg_compression',
                          'motion_blur', 'pixelate', 'saturate', 'shot_noise', 'snow', 'spatter', 'speckle_noise',
                          'zoom_blur'], f'Unknown corruption: {corruption}'
    
    validdir = os.path.join(root, corruption, str(level))
    test = SelectedRotateImageFolder(
        validdir, transforms, original=False, rotation=False
    )
    ckpt_dir = os.path.join(ckpt, "imagenet_c")

    if not os.path.exists(ckpt_dir):
        os.makedirs(ckpt_dir)
    ckpt_path = os.path.join(ckpt_dir, "list.pickle")
    if not os.path.exists(ckpt_path):
        idx = torch.randperm(len(test))
        idx = [i.item() for i in idx]
        with open(ckpt_path, "wb") as f:
            pickle.dump(idx, f)
    else:
        with open(ckpt_path, "rb") as f:
            idx = pickle.load(f)
    
    test.samples = [test.samples[i] for i in idx]
    test.switch_mode(True, False)
    test_loader =  torch.utils.data.DataLoader(test, batch_size = batch_size, shuffle = False,
                                               num_workers = workers, pin_memory = True)

    return test, test_loader

def load_cifar10_c(root, corruption, level=5, batch_size=64, workers=4, transforms=None, ckpt=None):
    assert os.path.exists(root), f'Path {root} does not exist'
    assert corruption in ['brightness', 'contrast', 'defocus_blur', 'elastic_transform', 'fog', 'frost',
                          'gaussian_blur', 'gaussian_noise', 'glass_blur', 'impulse_noise', 'jpeg_compression',
                          'motion_blur', 'pixelate', 'saturate', 'shot_noise', 'snow', 'spatter', 'speckle_noise',
                          'zoom_blur'], f'Unknown corruption: {corruption}'
    xtest, ytest = load_cifar10c(n_examples=10000, severity=level, data_dir=root, shuffle=False,
                                 corruptions=[corruption])
    teset = CustomCifarC_Dataset((xtest, ytest), transform=transforms)

    ckpt_dir = os.path.join(ckpt, 'cifar10_c')
    if not os.path.exists(ckpt_dir):
        os.makedirs(ckpt_dir)
    ckpt_path = os.path.join(ckpt_dir, 'list.pickle')
    if not os.path.exists(ckpt_path):
        idx = torch.randperm(len(teset))
        idx = [i.item() for i in idx]
        with open(ckpt_path, 'wb') as f:
            pickle.dump(idx, f)
    else:
        with open(ckpt_path, 'rb') as f:
            idx = pickle.load(f)
    teset = torch.utils.data.Subset(teset, idx)

    teloader = torch.utils.data.DataLoader(teset, batch_size=batch_size, shuffle=False, num_workers=workers,
                                           pin_memory=True)
    return teset, teloader


def load_cifar100_c(root, corruption, level=5, batch_size=64, workers=4, transforms=None, ckpt=None):
    assert os.path.exists(root), f'Path {root} does not exist'
    assert corruption in ['brightness', 'contrast', 'defocus_blur', 'elastic_transform', 'fog', 'frost',
                          'gaussian_blur', 'gaussian_noise', 'glass_blur', 'impulse_noise', 'jpeg_compression',
                          'motion_blur', 'pixelate', 'saturate', 'shot_noise', 'snow', 'spatter', 'speckle_noise',
                          'zoom_blur'], f'Unknown corruption: {corruption}'

    xtest, ytest = load_cifar100c(n_examples=10000, severity=level, data_dir=root, shuffle=False,
                                  corruptions=[corruption])
    teset = CustomCifarC_Dataset((xtest, ytest), transform=transforms)

    ckpt_dir = os.path.join(ckpt, 'cifar100_c')
    if not os.path.exists(ckpt_dir):
        os.makedirs(ckpt_dir)
    ckpt_path = os.path.join(ckpt_dir, 'list.pickle')
    if not os.path.exists(ckpt_path):
        idx = torch.randperm(len(teset))
        idx = [i.item() for i in idx]
        with open(ckpt_path, 'wb') as f:
            pickle.dump(idx, f)
    else:
        with open(ckpt_path, 'rb') as f:
            idx = pickle.load(f)
    teset = torch.utils.data.Subset(teset, idx)

    teloader = torch.utils.data.DataLoader(teset, batch_size=batch_size, shuffle=False, num_workers=workers,
                                           pin_memory=True)
    return teset, teloader

def load_cifar10(root, batch_size=64, workers=4, split="train", transforms=None):
    assert os.path.exists(root), 'CIFAR10 root path does not exist: {}'.format(root)
    if split == 'train':
        dataset = torchvision.datasets.CIFAR10(root=root, train=True,
                                               transform=torchvision.transforms.ToTensor() if transforms is None else transforms, download= True)
    elif split == 'val':
        dataset = torchvision.datasets.CIFAR10(root=root, train=False,
                                               transform=torchvision.transforms.ToTensor() if transforms is None else transforms, download= True)
    elif split == 'all':
        dataset = torchvision.datasets.CIFAR10(root=root, train=True,
                                               transform=torchvision.transforms.ToTensor() if transforms is None else transforms, download= True)
        dataset2 = torchvision.datasets.CIFAR10(root=root, train=False,
                                                transform=torchvision.transforms.ToTensor() if transforms is None else transforms, download= True)
        dataset = torch.utils.data.ConcatDataset([dataset, dataset2])
    data_loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True,
                                              num_workers=workers, pin_memory=True)

    return dataset, data_loader


def load_cifar100(root, batch_size=64, workers=4, split="train", transforms=None):
    assert os.path.exists(root), 'CIFAR100 root path does not exist: {}'.format(root)
    if split == 'train':
        dataset = torchvision.datasets.CIFAR100(root=root, train=True,
                                                transform=torchvision.transforms.ToTensor() if transforms is None else transforms)
    elif split == 'val':
        dataset = torchvision.datasets.CIFAR100(root=root, train=False,
                                                transform=torchvision.transforms.ToTensor() if transforms is None else transforms)
    elif split == 'all':
        dataset = torchvision.datasets.CIFAR100(root=root, train=True,
                                                transform=torchvision.transforms.ToTensor() if transforms is None else transforms)
        dataset2 = torchvision.datasets.CIFAR100(root=root, train=False,
                                                 transform=torchvision.transforms.ToTensor() if transforms is None else transforms)
        dataset = torch.utils.data.ConcatDataset([dataset, dataset2])
    else:
        raise ValueError(f'Unknown split: {split}')
    data_loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True,
                                              num_workers=workers, pin_memory=True)
    return dataset, data_loader


def load_imagenet(root, batch_size=64, workers=1, split="val", transforms=None, ckpt=None):
    assert os.path.exists(root), 'ImageNet root path does not exist: {}'.format(root)
    dataset = torchvision.datasets.ImageNet(root=os.path.join(root, 'ImageNet'), split=split,
                                            transform=te_transforms if transforms is None else transforms)
    data_loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True,
                                              num_workers=workers, pin_memory=True)

    return dataset, data_loader

def load_dataset(dataset, root, batch_size = 64, workers = 4, split = "train",
                 adaptation = None, domain = None, level = None, 
                 ckpt = None, num_aug = 1, transforms = None):
    transforms = get_transform(dataset, adaptation, num_aug) if transforms is not None else transforms

    if dataset == "cifar10":
        return load_cifar10(root=root, batch_size=batch_size, workers=workers, split=split, transforms=transforms)
    elif dataset == "cifar100":
        return load_cifar100(root=root, batch_size=batch_size, workers=workers, split=split, transforms=transforms)
    elif dataset == "imagenet":
        return load_imagenet(root=root, batch_size=batch_size, workers=workers, split=split, transforms=transforms,
                             ckpt=ckpt)

    elif dataset == 'cifar10_c':
        return load_cifar10_c(root=root, corruption=domain, level=level, batch_size=batch_size, workers=workers,
                              transforms=transforms, ckpt=ckpt)
    elif dataset == 'cifar100_c':
        return load_cifar100_c(root=root, corruption=domain, level=level, batch_size=batch_size, workers=workers,
                               transforms=transforms, ckpt=ckpt)
    elif dataset == 'imagenet_c':
        return load_imagenet_c(root=os.path.join(root, 'ImageNet-C'), batch_size=batch_size, corruption=domain,
                               level=level, workers=workers,
                               transforms=transforms, ckpt=ckpt)
    
    else:
        raise ValueError('Unknown dataset: {}'.format(dataset))

def load_dataset_idx(dataset, root, batch_size=64, workers=4, split='train', adaptation=None, domain=None,
                     level=None, ckpt=None, num_aug=1):
    dataset, _ = load_dataset(dataset, root, batch_size, workers, split, adaptation, domain, level, ckpt, num_aug)
    dataset_idx = Dataset_Idx(dataset)
    data_loader = torch.utils.data.DataLoader(dataset_idx, batch_size=batch_size, shuffle=False, num_workers=workers,
                                              drop_last=False)
    return dataset_idx, data_loader