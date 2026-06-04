#!/bin/bash
#SBATCH --job-name=align
#SBATCH --partition=amd
#SBATCH --nodes=1
#SBATCH --mem=100G
#SBATCH --time=00:50:00
#SBATCH --output=/home/mtn1n22/affinity/experiments/holdOut-vae-experiment/slurm_outputs/data_processing/%j.out


/home/mtn1n22/.conda/envs/affinity/bin/python /home/mtn1n22/affinity/experiments/holdOut-vae-experiment/scripts/data_processing/align_tabula_to_scalebio_genes.py