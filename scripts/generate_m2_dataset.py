"""Thin entry point; all behaviour lives in robot_uncertainty.dataset (R4's identity covers it).

python scripts/generate_m2_dataset.py plan --out data/m2/pilot --dataset-id pilot
python scripts/generate_m2_dataset.py execute --out data/m2/pilot [--diagnostic]
python scripts/generate_m2_dataset.py assemble --out data/m2/pilot [--diagnostic]
python scripts/generate_m2_dataset.py validate --out data/m2/pilot
"""

from robot_uncertainty.dataset.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
