"""
Data module for CIFAR-10 dataset loading and augmentation.
"""

import os
import ssl
import urllib.request
import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Dataset
from typing import Tuple

# Fix SSL certificate issue for downloading CIFAR-10
try:
    _create_unverified_https_context = ssl._create_unverified_context
except AttributeError:
    pass
else:
    ssl._create_default_https_context = _create_unverified_https_context


def get_cifar10_transforms(config: dict, augment: bool = False) -> transforms.Compose:
    mean = config['dataset']['mean']
    std = config['dataset']['std']
    
    if augment:
        transform_list = [
            transforms.RandomCrop(config['dataset']['image_size'], padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(config['augmentation']['random_rotation']),
        ]
        
        if config['augmentation']['color_jitter']:
            transform_list.extend([
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1)
            ])
        
        transform_list.extend([
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])
    else:
        transform_list = [
            transforms.ToTensor(),
            transforms.Normalize(mean, std)
        ]
    
    return transforms.Compose(transform_list)


def download_cifar10_manual(data_dir: str = './data'):
    """
    Manually download CIFAR-10 dataset using alternative method.
    """
    import urllib.request
    import tarfile
    
    data_path = os.path.join(data_dir, 'cifar-10-batches-py')
    if os.path.exists(data_path):
        print("CIFAR-10 dataset already exists.")
        return True
    
    print("Downloading CIFAR-10 dataset manually...")
    
    # Alternative URLs
    urls = [
        'https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz',
        'http://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz'
    ]
    
    for url in urls:
        try:
            print(f"Trying: {url}")
            # Set custom opener with SSL verification disabled
            import urllib.request
            ctx = ssl.create_default_context()
            ctx.check_hostname = False
            ctx.verify_mode = ssl.CERT_NONE
            
            tar_path = os.path.join(data_dir, 'cifar-10-binary.tar.gz')
            urllib.request.urlretrieve(url, tar_path)
            
            # Extract
            print("Extracting...")
            with tarfile.open(tar_path, 'r:gz') as tar:
                tar.extractall(data_dir)
            
            os.remove(tar_path)
            print("CIFAR-10 dataset downloaded successfully!")
            return True
        except Exception as e:
            print(f"Failed: {e}")
            continue
    
    return False


def load_cifar10(config: dict, augment: bool = False, data_dir: str = None) -> Tuple[Dataset, Dataset]:
    if data_dir is None:
        data_dir = config.get('dataset', {}).get('data_dir', './data')
    
    train_transform = get_cifar10_transforms(config, augment=augment)
    test_transform = get_cifar10_transforms(config, augment=False)
    
    try:
        train_dataset = torchvision.datasets.CIFAR10(
            root=data_dir,
            train=True,
            download=True,
            transform=train_transform
        )
        
        test_dataset = torchvision.datasets.CIFAR10(
            root=data_dir,
            train=False,
            download=True,
            transform=test_transform
        )
    except Exception as e:
        print(f"Auto-download failed: {e}")
        print("Attempting manual download...")
        
        if download_cifar10_manual(data_dir):
            # Try loading again
            train_dataset = torchvision.datasets.CIFAR10(
                root=data_dir,
                train=True,
                download=False,
                transform=train_transform
            )
            test_dataset = torchvision.datasets.CIFAR10(
                root=data_dir,
                train=False,
                download=False,
                transform=test_transform
            )
        else:
            raise RuntimeError("Failed to download CIFAR-10 dataset. Please download manually from https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz and extract to ./data/")
    
    return train_dataset, test_dataset


def get_dataloaders(config: dict, augment_train: bool = False) -> Tuple[DataLoader, DataLoader]:
    train_dataset, test_dataset = load_cifar10(config, augment=augment_train)
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=True,
        num_workers=config['training']['num_workers'],
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=False,
        num_workers=config['training']['num_workers'],
        pin_memory=True
    )
    
    return train_loader, test_loader


class MixUp:
    def __init__(self, alpha: float = 0.2):
        self.alpha = alpha
    
    def __call__(self, batch: torch.Tensor, labels: torch.Tensor):
        if self.alpha > 0:
            lam = torch.distributions.Beta(self.alpha, self.alpha).sample()
        else:
            lam = 1.0
        
        batch_size = batch.size(0)
        index = torch.randperm(batch_size).to(batch.device)
        
        mixed_batch = lam * batch + (1 - lam) * batch[index]
        labels_a, labels_b = labels, labels[index]
        
        return mixed_batch, labels_a, labels_b, lam


class CutMix:
    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha
    
    def __call__(self, batch: torch.Tensor, labels: torch.Tensor):
        if self.alpha > 0:
            lam = torch.distributions.Beta(self.alpha, self.alpha).sample()
        else:
            lam = 1.0
        
        batch_size = batch.size(0)
        index = torch.randperm(batch_size).to(batch.device)
        
        W = batch.size(2)
        H = batch.size(3)
        
        cut_rat = torch.sqrt(1. - lam)
        cut_w = int(W * cut_rat)
        cut_h = int(H * cut_rat)
        
        cx = torch.randint(0, W, (1,)).item()
        cy = torch.randint(0, H, (1,)).item()
        
        bbx1 = torch.clip(cx - cut_w // 2, 0, W)
        bby1 = torch.clip(cy - cut_h // 2, 0, H)
        bbx2 = torch.clip(cx + cut_w // 2, 0, W)
        bby2 = torch.clip(cy + cut_h // 2, 0, H)
        
        mixed_batch = batch.clone()
        mixed_batch[:, :, bbx1:bbx2, bby1:bby2] = batch[index, :, bbx1:bbx2, bby1:bby2]
        
        lam = 1 - ((bbx2 - bbx1) * (bby2 - bby1) / (W * H))
        
        labels_a, labels_b = labels, labels[index]
        
        return mixed_batch, labels_a, labels_b, lam
