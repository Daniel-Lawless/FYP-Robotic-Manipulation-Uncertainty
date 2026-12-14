from __future__ import annotations

from robot_uncertainty.dataset.files import IntegrityError
from robot_uncertainty.formal import config
from robot_uncertainty.stochastic.validate import RunError


def scientific_plan(plan: dict) -> bool:
    """A formal plan of the scientific (not diagnostic) specification. The classification is
    the authoritative one: the recorded configuration must be this code's exactly for its study
    (config.check_configuration), and the plan's study and top-level specification must be that
    configuration's. A diagnostic flag alone, however consistently rehashed, decides nothing."""
    try:
        spec = config.check_configuration(plan["configuration"])
    except (IntegrityError, KeyError, TypeError) as error:
        raise RunError(f"the plan's formal specification does not validate: {error}") from error
    if plan.get("spec") != spec.as_json() or plan["spec"].get("study") != spec.study:
        raise RunError("the plan's study and specification are not its configuration's")
    return not spec.diagnostic
