#!/bin/bash
# Run the tests on a compute node of the Rostock PCI group (platzhirsch / wildsau). Not on the login machine.
# Submit from the repository root:
#   sbatch scripts/pytest.sbatch                                   all tests
#   sbatch scripts/pytest.sbatch tests/test_spectral.py -k cosine  pytest arguments pass through
#   ENV_NAME=md2nmrd sbatch scripts/pytest.sbatch tests/test_regression_v01.py     the 2023 code, old environment
# Result: pytest-<job>.log in the repository root. `sbatch --wait` returns the exit code of pytest.
# Files a test writes to tests/output/ are copied back to tests/output/.
#SBATCH -J pytest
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
trap 'cp -r "$scratchdir"/tests/output "$rootdir"/tests/ 2>/dev/null; cd /; rm -rf "$scratchdir"' EXIT
mkdir -p "$scratchdir" && cd "$scratchdir"
cp -r "$rootdir"/tests "$rootdir"/pyproject.toml .

set +u
export MAMBA_ROOT_PREFIX=/data_2/ptc/emock/mamba
eval "$(/home/ptc/emock/.local/opt/mundo/bin/micromamba shell hook -s bash)"
micromamba activate /data_2/ptc/emock/envs/${ENV_NAME:-md2nmrdp}
set -u
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MPLBACKEND=Agg MPLCONFIGDIR=$scratchdir/.mpl PYTHONDONTWRITEBYTECODE=1
echo "$(hostname), $(python --version), env ${ENV_NAME:-md2nmrdp}, commit $(git -C "$rootdir" rev-parse --short HEAD 2>/dev/null)"
python -m pytest -p no:cacheprovider --basetemp="$scratchdir/tmp" "$@"
