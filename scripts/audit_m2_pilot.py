"""Thin entry point; the audit lives in robot_uncertainty.analysis.pilot_audit.

python scripts/audit_m2_pilot.py data/m2/pilot --out-dir results/m2_3_pilot_audit
"""

from robot_uncertainty.analysis.pilot_audit import main

if __name__ == "__main__":
    raise SystemExit(main())
