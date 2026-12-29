#!/bin/bash
# Water example, MD stage: 2048 TIP4P/2005, NVT, 298 K, GROMACS 2021.4 on a PCI GPU node.
# Writes the H atoms every 0.1 ps (md.xtc) and their structure (hw.gro) to $OUT (default run/298K/nvt).
# Needs START.gro of FreeDRelax: bash ../../tests/data/fetch_freedrelax.sh
# Submit from examples/water (extra arguments go to mdrun):
#   sbatch md.sbatch                                     production, nsteps of md.mdp (20 ns, about 4 h)
#   OUT=run/smoke sbatch md.sbatch -nsteps 100000        smoke run of 100 ps
#SBATCH -J water-md
#SBATCH -o %x-%j.out
#SBATCH --partition=nvidia_HP        # 6 h limit; nvidia / nvidia_ph / nvidia_ws for longer
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
#SBATCH --time=06:00:00
# Slurm does not schedule GPUs here: pick an idle one yourself
set -u
umask 022
rootdir=$SLURM_SUBMIT_DIR
outdir=$rootdir/${OUT:-run/298K/nvt}
scratchdir=/scratch/${USER}.${SLURM_JOB_ID}
copy_back() { mkdir -p "$outdir"; cp -rf "$scratchdir"/. "$outdir"/ 2>/dev/null; cd "$rootdir"; rm -rf "$scratchdir"; echo "scratch copied to $outdir and removed"; }
trap 'echo "job terminated (TERM/INT)"; copy_back; exit 1' TERM INT
mkdir -p "$scratchdir" && cd "$scratchdir"
echo "running in $scratchdir on $(hostname)"

cp "$rootdir"/md.mdp "$rootdir"/topol.top "$rootdir"/../../tests/data/freedrelax/MD/2048/298K/START.gro . || { copy_back; exit 1; }

export CUDA_VISIBLE_DEVICES=$(nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader,nounits | sort -t, -k2n -k3n | head -1 | cut -d, -f1)
echo "using GPU $CUDA_VISIBLE_DEVICES"
# what the modules cuda-11.4.3 and 9.3.0/4.1.2/3.3.10/11.4.3/gromacs-2021.4 set (`module` is not defined in batch shells)
sw=/hpc/Software/x86-64_Ubuntu-20
export PATH=$sw/9.3.0/4.1.2/3.3.10/11.4.3/gromacs-2021.4/bin:$sw/9.3.0/openmpi-4.1.2/bin:$sw/cuda-11.4.3/bin:$PATH
export LD_LIBRARY_PATH=$sw/cuda-11.4.3/lib64:${LD_LIBRARY_PATH:-}
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
{
  printf 'a hw\nq\n' | gmx_mpi make_ndx -f START.gro -o index.ndx &&
  gmx_mpi grompp -f md.mdp -c START.gro -p topol.top -n index.ndx -o md.tpr &&
  echo hw | gmx_mpi trjconv -s md.tpr -f START.gro -n index.ndx -o hw.gro &&
  gmx_mpi mdrun -deffnm md -ntomp "$SLURM_CPUS_PER_TASK" -nb gpu "$@"
} > run.log 2>&1 &
wait
status=$?
grep -A2 "Performance:" md.log
copy_back
exit $status
