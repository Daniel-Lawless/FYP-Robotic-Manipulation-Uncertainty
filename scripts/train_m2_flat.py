"""Thin entry point; the schedule lives in robot_uncertainty.ensemble.training.

python scripts/train_m2_flat.py pilot-smoke --dataset PILOT_ROOT --out-dir FRESH_DIR
python scripts/train_m2_flat.py dev1 --dataset DEV1_ROOT --pilot PILOT_ROOT --out-dir FRESH_DIR
    [--reproduce-config EARLIER_DEV1_OUT/run_config.json]
python scripts/train_m2_flat.py dev-union --pilot PILOT_ROOT --dev1 DEV1_ROOT \
    --dev2 DEV2_ROOT --out-dir FRESH_DIR [--reproduce-config EARLIER_UNION_OUT/run_config.json]
"""

import os

# Single-thread BLAS/OpenMP for the scientific run, set before NumPy or PyTorch load.
for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

from robot_uncertainty.ensemble.training import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
