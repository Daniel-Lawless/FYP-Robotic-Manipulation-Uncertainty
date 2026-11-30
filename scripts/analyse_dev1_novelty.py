"""Thin entry point; the diagnostic lives in robot_uncertainty.analysis.dev1_novelty.

python scripts/analyse_dev1_novelty.py DEV1_ROOT --pilot PILOT_ROOT --out-dir FRESH_DIR
"""

from robot_uncertainty.analysis.dev1_novelty import main

if __name__ == "__main__":
    raise SystemExit(main())
