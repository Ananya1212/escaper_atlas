#!/bin/bash
#SBATCH --job-name=tahoe_a549_build
#SBATCH --account=patel
#SBATCH --partition=short
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=192G
#SBATCH --output=/n/scratch/users/a/adm808/slurm_logs/tahoe_a549_build_%j.out
#SBATCH --error=/n/scratch/users/a/adm808/slurm_logs/tahoe_a549_build_%j.err

/n/groups/patel/adithya/acenv/bin/python /home/adm808/cancer_atlas/validation/tahoe_a549/build.py
