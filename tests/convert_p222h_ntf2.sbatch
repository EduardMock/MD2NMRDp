#!/bin/bash
# Convert the 2023 G2 tables of p222h_ntf2 to tests/data/p222h_ntf2/<T>K.npz on a PCI node (not on mundo).
# Submit from the repository root: sbatch tests/convert_p222h_ntf2.sbatch     Log: convert-<job>.log
#SBATCH -J convert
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

set +u
export MAMBA_ROOT_PREFIX=/data_2/ptc/emock/mamba
eval "$(/home/ptc/emock/.local/opt/mundo/bin/micromamba shell hook -s bash)"
micromamba activate /data_2/ptc/emock/envs/md2nmrdp
set -u
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK PYTHONDONTWRITEBYTECODE=1
echo "$(hostname), $(python --version), commit $(git -C "$rootdir" rev-parse --short HEAD 2>/dev/null)"
python "$rootdir"/tests/convert_p222h_ntf2.py out || exit 1
mkdir -p "$rootdir"/tests/data/p222h_ntf2 && cp out/*.npz "$rootdir"/tests/data/p222h_ntf2/
echo "load from NFS:"
cd "$rootdir"/tests/data/p222h_ntf2 && python -c "
import glob, time
from md2nmrdp.correlation import load
for f in sorted(glob.glob('*K.npz')):
    s = time.perf_counter(); load(f); print(f, f'{time.perf_counter() - s:.3f} s')"
