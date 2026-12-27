#!/bin/bash
# One GPU per sea value, all at the same time.
# Written from the public documentation of the GEANY cluster (MPI of Geoanthropology)
# and not tested there: check the module names and versions first with "find-module cuda".
#SBATCH --job-name=farming-scan
#SBATCH --partition=s.geany.gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8000
#SBATCH --time=01:00:00
#SBATCH --array=0-3
#SBATCH --output=scan_%a.log

module purge
module load gcc/15 cuda/13.2 python-waterboa   # python needs a version too
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

# before the first job, once on the login node:  ARCH=sm_89 bash build.sh
SEA=(10 20 40 80)
srun python scan.py --sea ${SEA[$SLURM_ARRAY_TASK_ID]}

# when all four jobs are done:  python evaluate.py
