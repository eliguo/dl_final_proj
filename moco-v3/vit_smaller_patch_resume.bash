#!/bin/bash
#SBATCH --job-name=moco_vitb_resume
#SBATCH --account= <REPLACE WITH YOUR ACCOUNT>
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=64
#SBATCH --mem=256G
#SBATCH --time=24:00:00
#SBATCH --output=logs/moco_vitb_resume_%j.out
#SBATCH --error=logs/moco_vitb_resume_%j.err

CHECKPOINT=/scratch/zh2025/workspace/moco-v3/checkpoints/checkpoint_0299.pth.tar
export CHECKPOINT

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

echo "Job ID:          $SLURM_JOB_ID"
echo "Num nodes:       $SLURM_JOB_NUM_NODES"
echo "Total tasks:     $SLURM_NTASKS"
echo "CUDA_VISIBLE_DEVICES: $CUDA_VISIBLE_DEVICES"
echo "CONDA_PREFIX:    $CONDA_PREFIX"
echo "Using PYTHON:    $PYTHON"
which python
$PYTHON --version

mkdir -p logs

echo "Working directory: $(pwd)"
echo "Resuming from checkpoint: $CHECKPOINT"
ls -ltr "$CHECKPOINT" || echo "WARNING: checkpoint not found!"

MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
MASTER_PORT=10007
export MASTER_ADDR MASTER_PORT

echo "MASTER_ADDR = $MASTER_ADDR"
echo "MASTER_PORT = $MASTER_PORT"

srun --ntasks-per-node=1 \
     --export=ALL,PYTHON,MASTER_ADDR,MASTER_PORT,CHECKPOINT \
     /bin/bash -c '
  echo "-----"
  echo "Node hostname: $(hostname)"
  echo "SLURM_NODEID  = $SLURM_NODEID"
  echo "SLURM_PROCID  = $SLURM_PROCID"
  echo "CUDA_VISIBLE_DEVICES = $CUDA_VISIBLE_DEVICES"
  echo "PYTHON (inside srun) = $PYTHON"
  echo "CHECKPOINT (inside srun) = $CHECKPOINT"
  $PYTHON --version
    
  # Resume training with restarted warmup and cosine schedule
  python -u main_moco.py \
    -a vit_base \
    -b 4096 \
    -j 32 \
    --optimizer adamw \
    --lr 1.5e-4 \
    --weight-decay 0.1 \
    --epochs 600 \
    --warmup-epochs 40 \
    --moco-m 0.99 \
    --moco-m-cos \
    --moco-t 0.2 \
    --crop-min 0.2 \
    --stop-grad-conv1 \
    --print-freq 50 \
    --multiprocessing-distributed \
    --world-size $SLURM_JOB_NUM_NODES \
    --rank $SLURM_NODEID \
    --dist-url "tcp://$MASTER_ADDR:$MASTER_PORT" \
    --resume "$CHECKPOINT" \
    "[replace with your own data set path]"
'
