#!/bin/bash
#SBATCH --job-name=eval-avae
#SBATCH --partition=scavenger_l4
#SBATCH --nodes=1
#SBATCH --gres=gpu:1 
#SBATCH --mem=16G
#SBATCH --time=00:10:00
#SBATCH --output=/home/mtn1n22/affinity/experiments/holdOut-vae-experiment/slurm_outputs/eval/%j.out

# Set working directory
cd /home/mtn1n22/affinity/experiments/holdOut-vae-experiment/results/results_987905_12_58_04_06_2026
echo "Working directory set to: $(pwd)"

# Load conda environment
source /iridisfs/ixsoftware/conda/miniconda-py3/etc/profile.d/conda.sh
source activate affinity

# Print active environment
echo "Conda environment '$CONDA_DEFAULT_ENV' is active."

# Set the maximum number of threads for NumExpr
export NUMEXPR_MAX_THREADS=${SLURM_CPUS_PER_TASK}

# Run the script
python /iridisfs/ddnb/affinity/affinity-vae-omics/run.py \
    --config_file /home/mtn1n22/affinity/experiments/holdOut-vae-experiment/eval_config.yml \
    --datafile /home/mtn1n22/affinity/experiments/holdOut-vae-experiment/data/ScaleBioPBMC_qc.h5ad \
    --cell_type_column_name celltype_level_1 \
    --backed \
    --classes /home/mtn1n22/affinity/experiments/holdOut-vae-experiment/only-CD8-class_lst.csv \
    --eval \
    --state /home/mtn1n22/affinity/experiments/holdOut-vae-experiment/results/results_987905_12_58_04_06_2026/states/avae_12_58_04_06_2026_E119_24_2.pt \
    --meta /home/mtn1n22/affinity/experiments/holdOut-vae-experiment/results/results_987905_12_58_04_06_2026/states/meta_12_58_04_06_2026_E119_24_2.pkl \


#     # Run the script
# python /iridisfs/ddnb/affinity/affinity-vae-omics/run.py \
#     --config_file /home/mtn1n22/affinity/experiments/holdOut-vae-experiment/eval_config.yml \
#     --datafile /home/mtn1n22/affinity/experiments/holdOut-vae-experiment/data/tabulaSapiensbroad_qcbroad_cellType_balanced_aligned_to_ScaleBioPBMC_qc.h5ad \
#     --cell_type_column_name cell_type \
#     --backed \
#     --classes /home/mtn1n22/affinity/experiments/holdOut-vae-experiment/only-tabula-B-class_lst.csv \
#     --eval \
#     --state /home/mtn1n22/affinity/experiments/holdOut-vae-experiment/results/results_988158_15_02_04_06_2026/states/avae_15_02_04_06_2026_E119_24_2.pt \
#     --meta /home/mtn1n22/affinity/experiments/holdOut-vae-experiment/results/results_988158_15_02_04_06_2026/states/meta_15_02_04_06_2026_E119_24_2.pkl \