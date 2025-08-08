import shutil
import subprocess
import sys
import os

from src.config import load_all_configs


def main() -> None:
    """Launch SLURM job with parameters from TOML configuration.
    
    This function:
    1. Loads SLURM configuration from TOML files passed as command-line arguments
    2. Generates a dynamic SLURM script based on the configuration
    3. Writes the script to the logs directory
    4. Submits the job using sbatch
    
    The configuration files are passed as command-line arguments and contain
    parameters for the SLURM job such as number of nodes, GPUs, time limit, etc.
    """
    # Load SLURM configuration
    config_files = sys.argv[1:]
    configs = load_all_configs(config_files)
    slurm_config = configs.slurm

    # Create experiment folder
    os.makedirs(configs.logging.exp_log_dir, exist_ok=True)

    # Generate dynamic SLURM script
    script_content = f"""#!/bin/bash

# SLURM configuration
#SBATCH --job-name=cifar10-train
#SBATCH --output={configs.logging.exp_log_dir}/out.log
#SBATCH --error={configs.logging.exp_log_dir}/err.log
#SBATCH --nodes={slurm_config.num_nodes}
#SBATCH --gpus-per-node={slurm_config.gpu_model}:{slurm_config.gpus_per_node}
#SBATCH --time={slurm_config.time_limit}
#SBATCH --account={slurm_config.account}

# Set up environment
# Run distributed training
if [ "$SLURM_NNODES" -eq 1 ]; then
    srun uv run torchrun --nproc_per_node={slurm_config.gpus_per_node} --standalone -m src.train "$@"
else
    head_node=$(scontrol show hostnames $SLURM_JOB_NODELIST | head -n 1)
    srun uv run torchrun --nproc_per_node={slurm_config.gpus_per_node} --nnodes={slurm_config.num_nodes} --node_rank=$SLURM_NODEID --master_addr=$head_node --master_port=29500 -m src.train "$@"
fi
"""
    
    # Ensure logs directory exists
    os.makedirs(configs.logging.exp_log_dir, exist_ok=True)
    os.makedirs(os.path.join(configs.logging.exp_log_dir, "configs"), exist_ok=True)
    os.makedirs(os.path.join(configs.logging.exp_log_dir, "checkpoints"), exist_ok=True)

    # Write dynamic script to logs directory
    script_path = os.path.join(configs.logging.exp_log_dir, "dynamic_train_slurm.sh")
    with open(script_path, "w") as f:
        f.write(script_content)
    
    # Copy config files into logs directory
    for index, config_file in enumerate(config_files):
        dest = os.path.join(configs.logging.exp_log_dir, "configs", f"{index}_{os.path.basename(config_file)}")
        shutil.copyfile(config_file, dest)
        config_files[index] = dest
    # Add an additional config file for the experiment directory
    additional_config_dir = os.path.join(configs.logging.exp_log_dir, "configs", f"{len(config_files)}_exp_dir.toml")
    with open(additional_config_dir, "w") as f:
        f.write("[logging]\n")
        f.write(f"sub_log_dir = '{configs.logging.sub_log_dir}'\n")
    config_files += [additional_config_dir]

    # Build sbatch command with parameters from TOML and pass through command line arguments
    sbatch_cmd = [
        "sbatch",
        script_path
    ] + config_files
    
    # Submit job
    print("Submitting SLURM job with the following parameters:")
    print(f"  Nodes: {slurm_config.num_nodes}")
    print(f"  GPUs per node: {slurm_config.gpus_per_node}")
    print(f"  Time limit: {slurm_config.time_limit}")
    if len(config_files) > 1:
        print(f"  Configuration files: {', '.join(config_files)}")

    try:
        result = subprocess.run(sbatch_cmd, check=True, capture_output=True, text=True)
        print("Job submitted successfully!")
        print(result.stdout)
    except subprocess.CalledProcessError as e:
        print("Failed to submit job:")
        print(e.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
