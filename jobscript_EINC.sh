#!/bin/bash

#SBATCH --job-name=2d-dipolar-CL
#SBATCH --output=2d-dipolar_%A_%a.out


#SBATCH --partition=batch

#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --time=120:00:00
#SBATCH --mem=16gb


set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"

echo "Node: $(hostname)"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-non_impostata}"
echo "GPU sul nodo:"
nvidia-smi || echo "nvidia-smi sul nodo non riuscito"
echo "GPU nel container:"
singularity exec --nv --app ido /containers/testing/f27_c21380p5_2023-10-16_2.img nvidia-smi || echo "nvidia-smi nel container non riuscito"

echo "Avvio simulazione: bosegascl${SLURM_ARRAY_TASK_ID:-0}"
singularity exec --nv --app ido /containers/testing/f27_c21380p5_2023-10-16_2.img ./bosegascl${SLURM_ARRAY_TASK_ID:-0}
