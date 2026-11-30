"""Thin entry point; the runner lives in robot_uncertainty.analysis.regeneration.

python scripts/verify_m2_regeneration.py "$HOME/fyp-data/m2/pilot" \
    --out-dir "$HOME/fyp-data/m2/pilot-verification"
"""

from robot_uncertainty.analysis.regeneration import main

if __name__ == "__main__":
    raise SystemExit(main())
