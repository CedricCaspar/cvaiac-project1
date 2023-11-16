#!/bin/bash

# Go to the current folder
SCRIPT_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )
cd $SCRIPT_DIR

# Setup environment (adapt if necessary)
source /srv/beegfs-benderdata/scratch/ac_course_10/data/conda/etc/profile.d/conda.sh #changed ${USER} to ac_course_10
conda activate py39

export DATA=/srv/beegfs-benderdata/scratch/ac_course/data/project_1/miniscapes.tar
export TMPDIR=/scratch/${USER}
export SAVEDIR=/srv/beegfs-benderdata/scratch/${USER}/data/ex1_submission

# setup weights and biases
export WANDB_API_KEY=$(cat "wandb.key")
export WANDB_DIR=${TMPDIR}
export WANDB_CACHE_DIR=${TMPDIR}
export WANDB_CONFIG_DIR=${TMPDIR}

# Extract dataset (do not change this)
echo "Extract miniscapes"
mkdir -p ${TMPDIR}
mkdir -p ${SAVEDIR}
tar -xf ${DATA} -C ${TMPDIR}

# BEGIN YOUR CHANGES HERE
export TEAM_ID=4

# Run training
echo "Start training"

# You can specify the hyperparameters and the experiment name here.
python -m source.scripts.train \
  --log_dir ${SAVEDIR} \
  --dataset_root ${TMPDIR}/miniscapes \
  --name test_task4 \
  --model_name adaptive_depth \
  --optimizer adam \
  --tasks depth \
  --optimizer_lr 0.0001 \
  --batch_size 16 \
  --pretrained True \
  --num_epochs 1 \
  --workers 4 \
  --loss_weight_semseg 0.5 \
  --loss_weight_depth 0.5 \
  --num_transformer_layers 3 \
  --workers_validation 4 \
  --batch_size_validation 16 \
  --optimizer_float_16 no \
  --aug_geom_reflect True \
  # ... you can pass further arguments as specified in utils/config.py
  # DO NOT FORGET ADDING BACKSLASHES for additional flags (except the last one)
# END YOUR CHANGES HERE

