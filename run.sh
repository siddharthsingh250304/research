#!/usr/bin/env bash
set -euo pipefail

# Helper to run a data-generation MD job in a directory
run_data_job() {
  local d="$1"
  echo "=== Data run in ${d} ==="
  cd "$d"
  # Build input (use checkpoint if present)
  if [[ -f npt.cpt ]]; then
    gmx grompp -f md.mdp -c npt.gro -t npt.cpt -p topol.top -o md.tpr
  else
    gmx grompp -f md.mdp -c npt.gro -p topol.top -o md.tpr
  fi
  # Run MD with PLUMED data-generation input
  gmx mdrun -deffnm md -plumed plumed.dat -nb gpu
  # Confirm data file exists
  [[ -f COLVAR_45D ]] || { echo "ERROR: COLVAR_45D missing in ${d}"; exit 1; }
  cd - >/dev/null
}

# 1) Data-generation MD in run1 and run2
run_data_job "run1"
run_data_job "run2"

# 2) Train TorchScript model on run1 data (z-score inside model)
echo "=== Training TorchScript model from run1/COLVAR_45D ==="
python3 model.py --input run1/COLVAR_45D --normalize --epochs 50 --batch 256 --lr 1e-3 --out rnd_mse_model_final.pt

# 3) Deploy model into run_biased
cp -f rnd_mse_model_final.pt run_biased/

# 4) Biased MD in run_biased
echo "=== Biased run in run_biased ==="
cd run_biased
if [[ -f npt.cpt ]]; then
  gmx grompp -f md.mdp -c npt.gro -t npt.cpt -p topol.top -o md.tpr
else
  gmx grompp -f md.mdp -c npt.gro -p topol.top -o md.tpr
fi
# Ensure PLUMED sees the model file referenced in plumed.dat
[[ -f rnd_mse_model_final.pt ]] || { echo "ERROR: model not found in run_biased/"; exit 1; }
gmx mdrun -deffnm md -plumed plumed.dat -nb gpu
cd - >/dev/null

echo "All runs completed."
