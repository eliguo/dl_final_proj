#!/bin/bash

#SBATCH --job-name=sigreg_byol_train
#SBATCH -D .
#SBATCH --output=logs/byol_%j.out
#SBATCH --error=logs/byol_%j.err
#SBATCH --nodes=1                   # number of nodes (can be overridden: sbatch --nodes=2 ...)
#SBATCH --ntasks-per-node=1         # one launcher task per node
#SBATCH --gres=gpu:4                # number of GPUs per node
#SBATCH --constraint=<REPLACE WITH YOUR RESOURFCE TYPE>         # constraint from example
#SBATCH --cpus-per-task=64          # e.g. 16 CPU * 4 GPUs
#SBATCH --mem=400G                  # total memory per node
#SBATCH -t 48:00:00
#SBATCH --account= <REPLACE WITH YOUR ACCOUNT>

# Environment setup
source ~/env.sh
conda activate lejepa_env
# Debug info
export NCCL_DEBUG=INFO
export NCCL_IB_HCA="=mlx5_0,=mlx5_1,=mlx5_4,=mlx5_5"

# Calculate world size
NNODES=${SLURM_NNODES}
GPUS_PER_NODE=4 # Must match --gres=gpu:4
WORLD_SIZE=$((NNODES * GPUS_PER_NODE))

head_node_ip=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
echo "Head node IP: $head_node_ip"
echo "Nodes: $NNODES"
echo "GPUs per node: $GPUS_PER_NODE"
echo "World size: $WORLD_SIZE"

LAUNCHER="accelerate launch \
    --num_processes $WORLD_SIZE \
    --num_machines $NNODES \
    --machine_rank \$SLURM_PROCID \
    --main_process_ip $head_node_ip \
    --main_process_port 29500 \
    --mixed_precision bf16 \
    "

SCRIPT="train_byol.py"

# Note: train_byol.py uses argparse, so we use --arg value syntax
SCRIPT_ARGS=" \
    --bs 128 \
    --epochs 800 \
    --use_sigreg
    $@ \
    "

CMD="$LAUNCHER $SCRIPT $SCRIPT_ARGS"

echo "Full command: $CMD"

# Ensure logs directory exists
mkdir -p logs

srun bash -c "$CMD"
