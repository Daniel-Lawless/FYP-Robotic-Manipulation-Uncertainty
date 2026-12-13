"""The approved scientific configuration is exact, versioned and has no fallback."""

import copy

import pytest
from formal_synthetic import PROTOCOL

from robot_uncertainty.dataset.files import IntegrityError
from robot_uncertainty.formal import config


def test_populations_and_ceiling():
    f = config.FORMAL
    assert dict(f.representative) == {
        **{d: 300 for d in range(5)},
        5: 150,
        6: 1000,
        7: 1000,
        8: 1000,
    }
    assert dict(f.calibration_roots) == {6: 500, 7: 500, 8: 500}
    assert (f.evaluation.study, f.evaluation.root_prefix) == ("m34_eval_v1", "m34e1")
    assert (f.calibration.study, f.calibration.root_prefix) == ("m34_oodcal_v1", "m34c1")
    roots = sum(n for _, n in f.representative)
    fixed = 2 * (roots + 1500 + 3000 + 300)
    assert (roots, fixed) == (4650, 18_900)
    assert fixed + 2 * 6000 + 2 * 600 == config.SCIENTIFIC_CEILING == 32_100
    assert config.OPERATIONAL_REPEATS == 84
    assert not f.diagnostic and not f.require_eligible


def test_protocol_identity(tmp_path):
    config.check_protocol(PROTOCOL)
    other = tmp_path / "p.md"
    other.write_bytes(PROTOCOL.read_bytes() + b"\n")
    with pytest.raises(IntegrityError):
        config.check_protocol(other)


def test_configuration_is_exact():
    value = config.scientific_configuration(config.FORMAL)
    assert config.check_configuration(value) is config.FORMAL

    def leaves(v, path=()):
        if isinstance(v, dict):
            for k in v:
                yield from leaves(v[k], (*path, k))
        else:
            yield path

    paths = list(leaves(value))
    assert len(paths) > 60
    for path in paths:  # a changed or missing value anywhere is refused
        for change in ("edit", "drop"):
            bad = copy.deepcopy(value)
            node = bad
            for k in path[:-1]:
                node = node[k]
            if change == "drop":
                del node[path[-1]]
            else:
                node[path[-1]] = ["changed"]
            with pytest.raises(IntegrityError):
                config.check_configuration(bad)
    with pytest.raises(IntegrityError):
        config.check_configuration({**value, "extra": 1})


def test_separator_is_never_embedded():
    with pytest.raises(IntegrityError):
        config.joined("a", "b|c")
