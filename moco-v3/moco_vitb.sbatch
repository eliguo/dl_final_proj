#!/bin/bash
#SBATCH --job-name=moco_vitb_resume
#SBATCH --account=csci_ga_2572-2025fa
#SBATCH --partition=g2-standard-48
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=24:00:00
#SBATCH --output=logs/moco_vitb_resume_%j.out
#SBATCH --error=logs/moco_vitb_resume_%j.err

#################### Fixed Python interpreter ####################
# Use the Python executable from your moco environment (output of `which python`)
PYTHON=$HOME/.conda/envs/moco/bin/python
export PYTHON

#################### Checkpoint to resume from ####################
# Make sure this file exists under /scratch/yg3030/dl_final_proj/moco-v3
CHECKPOINT=checkpoint_0199.pth.tar
export CHECKPOINT

#################### Environment setup ####################

module purge
eval "$(conda shell.bash hook)"
conda activate $HOME/.conda/envs/moco
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

echo "Job ID:              $SLURM_JOB_ID"
echo "Number of nodes:     $SLURM_JOB_NUM_NODES"
echo "Total tasks:         $SLURM_NTASKS"
echo "CUDA_VISIBLE_DEVICES $CUDA_VISIBLE_DEVICES"
echo "CONDA_PREFIX:        $CONDA_PREFIX"
echo "Using PYTHON:        $PYTHON"
which python
$PYTHON --version

mkdir -p logs

cd /scratch/yg3030/dl_final_proj/moco-v3
echo "Working directory: $(pwd)"
echo "Resuming from checkpoint: $CHECKPOINT"
ls -ltr "$CHECKPOINT" || echo "WARNING: checkpoint not found!"

#################### Distributed configuration (computed once) ####################

# Use the first node as the master
MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
MASTER_PORT=10001
export MASTER_ADDR MASTER_PORT

echo "MASTER_ADDR = $MASTER_ADDR"
echo "MASTER_PORT = $MASTER_PORT"

#################### Launch: one Python process per node ####################

srun --ntasks-per-node=1 \
     --export=ALL,PYTHON,MASTER_ADDR,MASTER_PORT,CHECKPOINT \
     /bin/bash -c '
  echo "--------------------------------"
  echo "Node hostname:       $(hostname)"
  echo "SLURM_NODEID:        $SLURM_NODEID"
  echo "SLURM_PROCID:        $SLURM_PROCID"
  echo "CUDA_VISIBLE_DEVICES $CUDA_VISIBLE_DEVICES"
  echo "PYTHON (inside srun) $PYTHON"
  echo "CHECKPOINT           $CHECKPOINT"
  $PYTHON --version

  # Note: --epochs is still set to 300.
  # Training will resume from checkpoint["epoch"] and continue forward.
  $PYTHON -u main_moco.py \
    -a vit_base \
    -b 4096 \
    -j 16 \
    --optimizer adamw \
    --lr 1.5e-4 \
    --weight-decay 0.1 \
    --epochs 300 \
    --warmup-epochs 20 \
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
    ../data
'