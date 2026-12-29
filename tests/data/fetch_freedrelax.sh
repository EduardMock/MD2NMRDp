#!/bin/bash
# Fetch the water example of FreeDRelax (Paschek et al., J. Chem. Phys. 160, 074102 (2024)) into
# tests/data/freedrelax/, keeping the paths of the upstream repository. The files are GPL-3 and
# stay out of git (.gitignore). Pinned to one upstream commit so the reference does not move.
#   bash tests/data/fetch_freedrelax.sh
set -euo pipefail
commit=01d2039390a36dc9eb3716916edec621d374a53f
repo=https://github.com/Paschek-Lab/FreeDRelax.git
dest=$(dirname "$(readlink -f "$0")")/freedrelax

inter=R1_R2_comb/example/r1_inter
intra=R1_R2_comb/example/r1_intra
files=(
  LICENSE
  R1_R2_comb/src/sdens_freed_hwang.f R1_R2_comb/src/sdens_kohlrausch.f R1_R2_comb/src/gen_omega_MHz.pl
  rwmc/src/scale_freed_hwang.f
  $inter/mkit.sh $inter/frequency_MHz.inp $inter/diff_273.dat $inter/diff_298.dat
  $inter/Jomega_inter_273.dat $inter/Jomega_inter_298.dat
  $inter/Jomega_inter_273_select.dat $inter/Jomega_inter_298_select.dat
  $inter/R1_inter_273.dat $inter/R1_inter_273_select.dat $inter/R1_inter_298_select.dat
  sdens/example/r1_inter/R1_inter_298.dat
  $intra/mkit.sh $intra/diff_273.dat $intra/diff_298.dat
  $intra/Jomega_intra_273.dat $intra/Jomega_intra_298.dat
  $intra/Jomega_intra_273_select.dat $intra/Jomega_intra_298_select.dat
  $intra/R1_intra_273.dat $intra/R1_intra_298.dat
  $intra/R1_intra_273_select.dat $intra/R1_intra_298_select.dat
  R1_R2_comb/example/r1_total/R1_total_273.dat R1_R2_comb/example/r1_total/R1_total_298.dat
  MD/2048/298K/START.gro MD/2048/298K/SIMXX.mdp MD/2048/298K/sim1out.mdp MD/2048/298K/topol.top
)
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
git -C "$tmp" init -q
git -C "$tmp" fetch -q --depth 1 "$repo" "$commit"
for f in "${files[@]}"; do
  mkdir -p "$dest/$(dirname "$f")"
  git -C "$tmp" show "$commit:$f" > "$dest/$f"
done
echo "$commit" > "$dest/COMMIT"
echo "fetched ${#files[@]} files of FreeDRelax $commit into $dest"
