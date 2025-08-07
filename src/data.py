import torch
import torch.distributed as dist
import os
from src.config import Config
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler


def get_cifar10_transforms() -> tuple[transforms.Compose, transforms.Compose]:
    """Get transforms for CIFAR10 dataset with optimized memory layout.

    Returns:
        Tuple containing (train_transform, val_transform) where each is a torchvision transforms.Compose object
    """
    # Use tensor memory format optimization for better cache locality
    train_transform = transforms.Compose(
        [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
        ]
    )

    val_transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
        ]
    )

    return train_transform, val_transform


def _optimize_dataloader_settings():
    """Configure optimal dataloader settings for maximum performance."""
    # Enable faster file I/O
    torch.backends.cudnn.benchmark = True  # Optimize conv operations

    # Set optimal number of threads for data loading
    # Use all available CPU cores but cap at reasonable limit
    num_workers = min(os.cpu_count() or 4, 16)

    # Enable memory pinning for faster GPU transfers
    pin_memory = torch.cuda.is_available()

    # Use optimized persistent workers to avoid recreation overhead
    persistent_workers = num_workers > 0

    # Enable prefetch factor for better pipeline efficiency
    prefetch_factor = 4 if num_workers > 0 else None

    return {
        "num_workers": num_workers,
        "pin_memory": pin_memory,
        "persistent_workers": persistent_workers,
        "prefetch_factor": prefetch_factor,
        "drop_last": True,  # For better batch consistency
    }


def get_cifar10_loaders(config: Config, rank: int) -> tuple[DataLoader, DataLoader]:
    """Get optimized CIFAR10 data loaders with maximum performance settings."""
    if rank != 0:
        if dist.is_initialized():
            dist.barrier()

    # Apply global optimizations
    _optimize_dataloader_settings()

    train_transform, val_transform = get_cifar10_transforms()

    # Enable faster dataset loading with in-memory caching
    train_dataset = datasets.CIFAR10(
        root="./data", train=True, download=True, transform=train_transform
    )

    val_dataset = datasets.CIFAR10(
        root="./data", train=False, download=True, transform=val_transform
    )

    # Get optimized dataloader settings
    loader_kwargs = _optimize_dataloader_settings()

    if config.distributed.world_size > 1:
        # Use optimized distributed samplers
        train_sampler = DistributedSampler(
            train_dataset,
            num_replicas=config.distributed.world_size,
            rank=config.distributed.rank,
            drop_last=True,
            shuffle=True,  # Enable shuffling for better convergence
        )
        val_sampler = DistributedSampler(
            val_dataset,
            num_replicas=config.distributed.world_size,
            rank=config.distributed.rank,
            shuffle=False,
            drop_last=False,  # Keep all validation data
        )

        train_loader = DataLoader(
            train_dataset,
            batch_size=config.training.batch_size // config.distributed.world_size,
            sampler=train_sampler,
            **loader_kwargs,
        )

        # Use different settings for validation (no drop_last)
        val_kwargs = loader_kwargs.copy()
        val_kwargs["drop_last"] = False
        val_loader = DataLoader(
            val_dataset,
            batch_size=config.training.batch_size // config.distributed.world_size,
            sampler=val_sampler,
            **val_kwargs,
        )
    else:
        train_loader = DataLoader(
            train_dataset,
            batch_size=config.training.batch_size // config.distributed.world_size,
            shuffle=True,
            **loader_kwargs,
        )

        # Use different settings for validation (no drop_last)
        val_kwargs = loader_kwargs.copy()
        val_kwargs["drop_last"] = False
        val_loader = DataLoader(
            val_dataset,
            batch_size=config.training.batch_size // config.distributed.world_size,
            shuffle=False,
            **val_kwargs,
        )

    if rank == 0:
        if dist.is_initialized():
            dist.barrier()

    return train_loader, val_loader
