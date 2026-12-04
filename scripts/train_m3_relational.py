"""Thin entry point; the commands live in robot_uncertainty.ensemble.relational_cli.

python scripts/train_m3_relational.py probe --out FRESH_DIR
python scripts/train_m3_relational.py fit --out FRESH_DIR [--config CFG.json] [--members K]
python scripts/train_m3_relational.py manifest --out PROGRAMME --search-seed SEED
python scripts/train_m3_relational.py screen --programme PROGRAMME [--recover]
python scripts/train_m3_relational.py select --programme PROGRAMME [--recover]
python scripts/train_m3_relational.py final --programme PROGRAMME [--recover]
python scripts/train_m3_relational.py curve --programme PROGRAMME [--recover]
python scripts/train_m3_relational.py predict --fit FIT_DIR [FIT_DIR ...] --out FRESH_DIR
python scripts/train_m3_relational.py reproduce --fit FIT_DIR --out FRESH_DIR
(--dataset defaults to the accepted m3_dev_v1 bundle.)
"""

import os

# Single-thread BLAS/OpenMP, forced before NumPy or PyTorch load; the commands refuse to
# run unless all three are 1.
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

from robot_uncertainty.ensemble.relational_cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
