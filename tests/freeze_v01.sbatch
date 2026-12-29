#!/bin/bash
# Freeze the numbers of md2nmrdp 0.1 (DDrelax, 2023) in the old env md2nmrd on a PCI node.
# Submit from the repository root:   sbatch tests/freeze_v01.sbatch
# Result: tests/data/v01_p222h_ntf2_298K.npz and freeze_v01-<job>.log in the repository root.
#SBATCH -J freeze_v01
#SBATCH -o %x-%j.log
#SBATCH --partition=nvidia_HP
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=01:00:00
set -u
umask 022
rootdir=$SLURM_SUBMIT_DIR
scratchdir=/scratch/${USER}.${SLURM_JOB_ID}
trap 'cd /; rm -rf "$scratchdir"' EXIT
mkdir -p "$scratchdir" && cd "$scratchdir"
cp "$rootdir"/tests/freeze_v01.py .

set +u
export MAMBA_ROOT_PREFIX=/data_2/ptc/emock/mamba
eval "$(/home/ptc/emock/.local/opt/mundo/bin/micromamba shell hook -s bash)"
micromamba activate /data_2/ptc/emock/envs/md2nmrd
set -u
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MPLBACKEND=Agg MPLCONFIGDIR=$scratchdir/.mpl PYTHONDONTWRITEBYTECODE=1
echo "$(hostname), $(python --version), env md2nmrd"
python freeze_v01.py "$scratchdir/v01_p222h_ntf2_298K.npz" || exit 1
mkdir -p "$rootdir"/tests/data && cp "$scratchdir/v01_p222h_ntf2_298K.npz" "$rootdir"/tests/data/
