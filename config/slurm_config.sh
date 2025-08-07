#!/bin/bash

# Parse SLURM configuration from TOML
eval $(python scripts/parse_slurm_config.py)

# Set SLURM parameters based on parsed values
#SBATCH --nodes=$SLURM_NODES
#SBATCH --ntasks-per-node=$SLURM_GPUS_PER_NODE
#SBATCH --cpus-per-task=$SLURM_CPUS_PER_TASK
#SBATCH --partition=$SLURM_PARTITION
#SBATCH --time=$SLURM_TIME_LIMIT
