import torch
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from src.config_models import Config, SGDOptimConfig, CosineAnnealingLRConfig
from typing import Callable, List, Sequence, Tuple

OPTIMIZER_FN = Callable[[Sequence[Tuple[str, torch.nn.Parameter | torch.Tensor]]], optim.Optimizer]
LR_SCHEDULER_FN = Callable[[optim.Optimizer], torch.optim.lr_scheduler.LRScheduler]

def _get_param_groups(params: Sequence[Tuple[str, torch.nn.Parameter | torch.Tensor]],
                      weight_decay: float) -> List[dict]:
    """Helper function to create parameter groups for optimizer."""
    param_groups = [
        {"params": [], "weight_decay": weight_decay},
        {"params": [], "weight_decay": 0.0}
    ]
    for name, param in params:
        if "bias" in name:
            param_groups[1]["params"].append(param)
        else:
            param_groups[0]["params"].append(param)
    return param_groups


def create_optimizer_fn(config: Config) -> OPTIMIZER_FN:
    train_config = config.training
    optim_config = config.training.optim
    if isinstance(optim_config, SGDOptimConfig):
        return lambda params: torch.optim.SGD(
            _get_param_groups(params, optim_config.weight_decay),
            lr=train_config.learning_rate,
            momentum=optim_config.momentum,
            weight_decay=optim_config.weight_decay,
        )
    else:
        raise ValueError(f"Unsupported optimizer config: {optim_config}")


def create_optimizer(model: torch.nn.Module, config: Config) -> optim.Optimizer:
    """Create optimizer based on configuration.

    Args:
        model: PyTorch model whose parameters will be optimized
        config: Configuration object containing optimizer settings

    Returns:
        Configured optimizer
    """
    optim_fn = create_optimizer_fn(config)
    return optim_fn([(name, param) for name, param in model.named_parameters() if param.requires_grad])


def create_scheduler_fn(config: Config, num_batches: int) -> LR_SCHEDULER_FN:
    train_config = config.training
    lr_scheduler_config = train_config.lr_scheduler
    if isinstance(lr_scheduler_config, CosineAnnealingLRConfig):
        def cosine_scheduler_fn(optimizer: optim.Optimizer) -> torch.optim.lr_scheduler.LRScheduler:
            warmup_steps = lr_scheduler_config.warmup_epochs * num_batches
            if warmup_steps > 0:
                warmup_scheduler = optim.lr_scheduler.LinearLR(
                    optimizer,
                    start_factor=lr_scheduler_config.warmup_decay_rate,
                    total_iters=warmup_steps,
                )
                cosine_scheduler = optim.lr_scheduler.CosineAnnealingLR(
                    optimizer,
                    T_max=(train_config.epochs - lr_scheduler_config.warmup_epochs) * num_batches,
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
            return scheduler
        return cosine_scheduler_fn
    else:
        raise ValueError(f"Unsupported lr_scheduler config: {train_config.lr_scheduler}")


def create_scheduler(optimizer: optim.Optimizer, config: Config, num_batches: int) -> torch.optim.lr_scheduler.LRScheduler:
    """Create learning rate scheduler based on configuration."""
    lr_scheduler_fn = create_scheduler_fn(config, num_batches)
    return lr_scheduler_fn(optimizer)
