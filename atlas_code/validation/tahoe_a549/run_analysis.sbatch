#!/bin/bash
#SBATCH --job-name=tahoe_a549_analysis
#SBATCH --account=patel
#SBATCH --partition=short
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=192G
#SBATCH --output=/n/scratch/users/a/adm808/slurm_logs/tahoe_run_analysis_%j.out
#SBATCH --error=/n/scratch/users/a/adm808/slurm_logs/tahoe_run_analysis_%j.err

/n/groups/patel/adithya/acenv/bin/python /home/adm808/cancer_atlas/validation/tahoe_a549/run_analysis.py
