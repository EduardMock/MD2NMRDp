#!/bin/bash
# Water example, NMRD stage: runs nmrd_run.py (compute at 298 K on 32 CPUs, then the profile) on platzhirsch.
# The positions file of compute (about 10 GB) goes to the job's /scratch; results to run/analysis and run/results.
# Submit from examples/water (arguments go to nmrd_run.py):
#   sbatch nmrd.sbatch              compute and profile
#   sbatch nmrd.sbatch run          profile only
#SBATCH -J water-nmrd
#SBATCH -o %x-%j.out
#SBATCH --partition=nvidia_ph
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=28G
#SBATCH --time=06:00:00
set -u
umask 022
rootdir=$SLURM_SUBMIT_DIR
scratchdir=/scratch/${USER}.${SLURM_JOB_ID}
trap 'cd /; rm -rf "$scratchdir"' EXIT
mkdir -p "$scratchdir" && cd "$scratchdir"

set +u
export MAMBA_ROOT_PREFIX=/data_2/ptc/emock/mamba
eval "$(/home/ptc/emock/.local/opt/mundo/bin/micromamba shell hook -s bash)"
micromamba activate /data_2/ptc/emock/envs/md2nmrdp
set -u
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg MPLCONFIGDIR=$scratchdir/.mpl
echo "$(hostname), $(date), commit $(git -C "$rootdir" rev-parse --short HEAD 2>/dev/null)"
/usr/bin/time -v python -u "$rootdir"/nmrd_run.py "$@"
