import os
import time
from pydantic import BaseModel, Field, computed_field
from functools import cached_property
from typing import Literal, Union


class _BaseModel(BaseModel):
    model_config = {
        "extra": "forbid",  # Disallow extra fields
    }


class ModelConfig(_BaseModel):
    name: Literal["WideResNet"] = Field(
        default="WideResNet", description="Name of the model"
    )
    depth: int = Field(default=1, description="Depth of the model")
    width_factor: int = Field(default=1, description="Width factor of the model")
    num_classes: int = Field(default=1, description="Number of classes in the model")
    dropout_rate: float = Field(default=0.0, description="Dropout rate of the model")


class SGDOptimConfig(_BaseModel):
    name: Literal["sgd"] = Field(
        default="sgd", description="Name of the optimizer"
    )
    momentum: float = Field(default=0.9, description="Momentum for the optimizer")
    weight_decay: float = Field(default=5e-4, description="Weight decay for the optimizer")


ALL_OPTIMS = Union[SGDOptimConfig]


class CosineAnnealingLRConfig(_BaseModel):
    name: Literal["cosine_annealing"] = Field(
        default="cosine_annealing", description="Name of the learning rate scheduler"
    )
    warmup_epochs: int = Field(default=10, description="Number of warmup epochs")
    warmup_decay_rate: float = Field(default=0.1, description="Warmup decay rate for cosine annealing")
    eta_min: float = Field(default=0.0, description="Minimum learning rate for cosine annealing")


ALL_LR_SCHEDULERS = Union[CosineAnnealingLRConfig]


class TrainingConfig(_BaseModel):
    batch_size: int = Field(default=128, description="Batch size for training")
    learning_rate: float = Field(default=0.1, description="Learning rate for training")
    epochs: int = Field(default=200, description="Number of epochs for training")
    optim: ALL_OPTIMS = Field(default_factory=SGDOptimConfig, discriminator="name",
                              description="Optimizer configuration")
    lr_scheduler: ALL_LR_SCHEDULERS = Field(default_factory=CosineAnnealingLRConfig, discriminator="name",
                                             description="Learning rate scheduler configuration")
    seed: int = Field(default=42, description="Random seed for reproducibility")


class LoggingConfig(_BaseModel):
    log_dir: str = Field(default="./logs", description="Directory for logging")
    wandb_project: str = Field(
        default="cifar10-train", description="Weights and Biases project name"
    )
    sub_log_dir: str = Field(default_factory=lambda: time.strftime("%m%d-%H%M%S"), repr=False)

    @computed_field
    @cached_property
    def exp_log_dir(self) -> str:
        return os.path.join(self.log_dir, self.sub_log_dir)


class DistributedConfig(_BaseModel):
    backend: str = Field(default="nccl", description="Backend for distributed training")
    init_method: str = Field(
        default="env://", description="Initialization method for distributed training"
    )

    @cached_property
    def world_size(self) -> int:
        """Get the world size from the environment variable or default to 1."""
        return int(os.getenv("WORLD_SIZE", 1))

    @cached_property
    def rank(self) -> int:
        """Get the rank from the environment variable or default to 0."""
        return int(os.getenv("RANK", 0))

    @cached_property
    def local_rank(self) -> int:
        """Get the local rank from the environment variable or default to 0."""
        return int(os.getenv("LOCAL_RANK", 0))


class SlurmConfig(_BaseModel):
    num_nodes: int = Field(default=1, description="Number of nodes for Slurm")
    gpus_per_node: int = Field(
        default=1, description="Number of GPUs per node for Slurm"
    )
    time_limit: str = Field(default="04:00:00", description="Time limit for Slurm")
    gpu_model: str = Field(default="A40", description="GPU model for Slurm")

    @cached_property
    def account(self) -> str:
        """Get the Slurm account from the environment variable or default to an empty string."""
        return os.getenv("account", "missing_account")


class Config(_BaseModel):
    model: ModelConfig = Field(
        default_factory=ModelConfig, description="Model configuration"
    )
    training: TrainingConfig = Field(
        default_factory=lambda: TrainingConfig(seed=42),
        description="Training configuration",
    )
    logging: LoggingConfig = Field(
        default_factory=LoggingConfig, description="Logging configuration"
    )
    distributed: DistributedConfig = Field(
        default_factory=DistributedConfig,
        description="Distributed training configuration",
    )
    slurm: SlurmConfig = Field(
        default_factory=SlurmConfig, description="Slurm configuration"
    )
