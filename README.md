# WideResNet CIFAR10 Training Project

This project implements training of WideResNet on CIFAR10 dataset with support for distributed training using DistributedDataParallel (DDP) and SLURM job scheduling.

## Project Structure

```
.
├── config/                 # Configuration files in TOML format
│   ├── model_config.toml   # Model hyperparameters
│   ├── train_config.toml   # Training hyperparameters
│   └── dist_config.toml   # Distributed training configuration
├── src/                    # Source code
│   ├── config.py           # Configuration loading utilities
│   ├── model.py           # WideResNet model implementation
│   ├── data.py            # Data loading and preprocessing
│   ├── trainer.py         # Training loop implementation
│   └── train.py           # Main training script
└── scripts/               # SLURM training scripts
    ├── train_slurm.sh     # SLURM job script
    └── launch_slurm.py   # Script to launch SLURM jobs with TOML config
```

## Configuration

The project uses TOML files for configuration:

1. `config/model_config.toml` - Model architecture parameters
2. `config/train_config.toml` - Training hyperparameters
3. `config/dist_config.toml` - Distributed training settings

## Usage

### Single GPU Training

```bash
python -m src.train
```

### Distributed Training with SLURM

```bash
python scripts/launch_slurm.py config/model_config.toml config/train_config.toml config/dist_config.toml
```

This will submit a job to SLURM with parameters from the specified configuration files, where later files override earlier ones.

## Dependencies

Dependencies are managed with `uv` and specified in `pyproject.toml`:

- torch
- torchvision
- loguru
- pandas
- pydantic
- tomli
- tomli-w
- wandb

Install dependencies with:

```bash
uv sync
```
