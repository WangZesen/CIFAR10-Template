import wandb
import torch
import tomli_w
import numpy as np
import random
from loguru import logger
import os
import sys
import torch.distributed as dist

from src.config import load_all_configs
from src.model import create_model
from src.data import get_cifar10_loaders
from src.trainer import train_model


def main() -> None:
    """Main training function.

    This function orchestrates the training process by:
    1. Loading configuration files
    2. Setting up distributed training if needed
    3. Initializing the model and data loaders
    4. Starting the training process

    The configuration files are passed as command-line arguments.
    """
    # Enable cuDNN benchmark mode for faster training
    torch.backends.cudnn.benchmark = True

    # Load all configurations from command-line arguments
    config_files: list[str] = sys.argv[1:]
    configs = load_all_configs(config_files)
    # Get distributed info
    rank = configs.distributed.rank
    world_size = configs.distributed.world_size
    local_rank = configs.distributed.local_rank

    # Setup logger
    if rank == 0:
        logger.remove(0)
        logger.add(sys.stdout, level="INFO")
        logger.add(
            os.path.join(configs.logging.exp_log_dir, "train.log"),
            level="INFO",
            rotation="100 MB",
        )
    else:
        logger.remove()
        logger.add(sys.stdout, level="WARNING")

    # Initialize distributed process group if needed
    if world_size > 1:
        dist.init_process_group(
            backend=configs.distributed.backend,
            init_method=configs.distributed.init_method,
        )
        torch.cuda.set_device(local_rank)

    # Set seed for random processes
    torch.manual_seed(configs.training.seed)
    random.seed(configs.training.seed)
    np.random.seed(configs.training.seed)

    # Create model
    model = create_model(configs)
    logger.info(f"Created model: {configs.model.name}")

    # Get data loaders
    train_loader, val_loader = get_cifar10_loaders(configs, rank)
    logger.info("Created data loaders")

    # Setup wandb logging
    logging_config = configs.logging
    if rank == 0 and logging_config.wandb_project:
        wandb.init(
            project=logging_config.wandb_project,
            config=configs.model_dump(),
            dir=os.environ.get("TMPDIR", "/tmp"),
            save_code=True
        )
        logger.info(configs.model_dump())
    if rank == 0:
        with open(os.path.join(logging_config.exp_log_dir, "config.toml"), "wb") as f:
            tomli_w.dump(configs.model_dump(), f)

    # Train model
    train_model(model, train_loader, val_loader, configs)


if __name__ == "__main__":
    main()
