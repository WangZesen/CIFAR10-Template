import os
import wandb
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR, LRScheduler
from torch.utils.data import DistributedSampler
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from loguru import logger
from src.config import Config
from src.utils import average_metrics, collect_bn_stats


def setup_distributed_training(config: Config) -> tuple[torch.device, int, int]:
    """Setup distributed training environment.

    Args:
        config: Configuration object containing distributed training settings

    Returns:
        Tuple containing (device, rank, world_size)
    """
    dist_config = config.distributed

    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ["LOCAL_RANK"])
    else:
        rank = dist_config.rank
        world_size = dist_config.world_size
        local_rank = 0

    if dist_config.backend == "nccl":
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device("cpu")

    if not dist.is_initialized():
        dist.init_process_group(
            backend=dist_config.backend,
            init_method=dist_config.init_method,
            world_size=world_size,
            rank=rank,
        )

    return device, rank, world_size


def cleanup_distributed_training() -> None:
    """Clean up distributed training environment."""
    if dist.is_initialized():
        dist.destroy_process_group()


def create_optimizer(model: torch.nn.Module, config: Config) -> optim.Optimizer:
    """Create optimizer based on configuration.

    Args:
        model: PyTorch model whose parameters will be optimized
        config: Configuration object containing optimizer settings

    Returns:
        Configured optimizer
    """
    train_config = config.training
    optimizer = optim.SGD(
        model.parameters(),
        lr=train_config.learning_rate,
        momentum=train_config.momentum,
        weight_decay=train_config.weight_decay,
    )
    return optimizer


def create_scheduler(
    optimizer: optim.Optimizer, config: Config, num_batches: int
) -> LRScheduler | None:
    """Create learning rate scheduler based on configuration.

    Args:
        optimizer: Optimizer to be used with the scheduler
        config: Configuration object containing scheduler settings
        num_batches: Number of batches per epoch

    Returns:
        Configured learning rate scheduler or None if not specified
    """
    train_config = config.training

    if train_config.lr_scheduler == "cosine_annealing":
        warmup_steps = train_config.warmup_epochs * num_batches
        if warmup_steps > 0:
            warmup_scheduler = optim.lr_scheduler.LinearLR(
                optimizer,
                start_factor=config.training.lr_decay_rate,
                total_iters=warmup_steps,
            )
            cosine_scheduler = optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=(train_config.epochs - train_config.warmup_epochs) * num_batches,
                eta_min=0.0,
            )
            scheduler = optim.lr_scheduler.SequentialLR(
                optimizer,
                schedulers=[warmup_scheduler, cosine_scheduler],
                milestones=[warmup_steps],
            )
        else:
            scheduler = CosineAnnealingLR(
                optimizer, T_max=train_config.epochs * num_batches, eta_min=0.0
            )
    else:
        scheduler = None

    return scheduler


def train_epoch(
    model: torch.nn.Module,
    train_loader: torch.utils.data.DataLoader,
    optimizer: optim.Optimizer,
    scheduler: LRScheduler | None,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    """Train model for one epoch.

    Args:
        model: PyTorch model to be trained
        train_loader: DataLoader for training data
        optimizer: Optimizer for updating model parameters
        scheduler: Learning rate scheduler (optional)
        criterion: Loss function
        device: Device to run the training on
        epoch: Current epoch number
        config: Configuration object

    Returns:
        Average training loss for the epoch
    """
    model.train()
    train_loss = 0.0
    total = 0

    for _, (data, target) in enumerate(train_loader):
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()

        if scheduler is not None:
            scheduler.step()

        train_loss += loss.item()
        total += target.size(0)

    avg_loss = train_loss / len(train_loader)
    metrics = {"train_loss": avg_loss}
    metrics = average_metrics(metrics, total)

    return metrics["train_loss"]


def validate_epoch(
    model: torch.nn.Module,
    val_loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    """Validate model for one epoch.

    Args:
        model: PyTorch model to be validated
        val_loader: DataLoader for validation data
        criterion: Loss function
        device: Device to run the validation on
        epoch: Current epoch number

    Returns:
        Tuple containing (average validation loss, validation accuracy)
    """
    model.eval()
    val_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for batch_idx, (data, target) in enumerate(val_loader):
            data, target = data.to(device), target.to(device)
            output = model(data)
            loss = criterion(output, target)

            val_loss += loss.item()
            _, predicted = output.max(1)
            total += target.size(0)
            correct += predicted.eq(target).sum().item()

    accuracy = 100.0 * correct / total
    avg_loss = val_loss / len(val_loader)

    metrics = {"val_loss": avg_loss, "val_accuracy": accuracy}
    metrics = average_metrics(metrics, total)

    return metrics["val_loss"], metrics["val_accuracy"]


def train_model(
    model: torch.nn.Module,
    train_loader: torch.utils.data.DataLoader,
    val_loader: torch.utils.data.DataLoader,
    config: Config,
):
    """Train the model with the given configuration."""
    rank = config.distributed.rank
    local_rank = config.distributed.local_rank
    distributed = config.distributed.world_size > 1
    if torch.cuda.is_available():
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device("cpu")

    # Move model to device
    model = model.to(device)

    # Wrap model with DDP if distributed training
    if distributed:
        model = DDP(model, device_ids=[local_rank] if device.type == "cuda" else None)

    # Setup loss function
    criterion = nn.CrossEntropyLoss()

    # Setup optimizer
    optimizer = create_optimizer(model, config)

    # Setup scheduler
    scheduler = create_scheduler(optimizer, config, len(train_loader))

    logging_config = config.logging

    # Training loop
    train_config = config.training
    best_acc = 0.0

    for epoch in range(train_config.epochs):
        # Set epoch for distributed sampler
        if distributed:
            sampler = train_loader.sampler
            if isinstance(sampler, DistributedSampler):
                sampler.set_epoch(epoch)

        train_loss = train_epoch(
            model, train_loader, optimizer, scheduler, criterion, device
        )
        collect_bn_stats(train_loader, model, device)

        val_loss, val_acc = validate_epoch(model, val_loader, criterion, device)

        # Log metrics to wandb
        if rank == 0 and logging_config.wandb_project:
            wandb.log(
                {
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                    "val_accuracy": val_acc,
                },
                step=epoch + 1,
            )
        logger.info(f"[Epoch {epoch + 1}] Train Loss: {train_loss:.6f}")
        logger.info(
            f"[Epoch {epoch + 1}] Validation Loss: {val_loss:.6f}, Accuracy: {val_acc:.2f}%"
        )

        # Save best model
        if rank == 0 and val_acc > best_acc:
            best_acc = val_acc
            save_path = os.path.join(logging_config.exp_log_dir, "checkpoints", "best_model.pth")
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            if isinstance(model, DDP):
                torch.save(model.module.state_dict(), save_path)
            else:
                torch.save(model.state_dict(), save_path)
            logger.info(f"Saved best model with accuracy: {best_acc:.2f}%")
        if rank == 0 and epoch == train_config.epochs - 1:
            save_path = os.path.join(logging_config.exp_log_dir, "checkpoints", "final_model.pth")
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            if isinstance(model, DDP):
                torch.save(model.module.state_dict(), save_path)
            else:
                torch.save(model.state_dict(), save_path)
            logger.info("Saved final model.")

    # Cleanup distributed training
    if distributed:
        cleanup_distributed_training()
