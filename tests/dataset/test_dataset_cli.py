from robot_uncertainty.dataset import cli
from robot_uncertainty.dataset.files import loads, read_bytes, sha256

QUOTAS = '{"broad": {"id": 2}}'


def plan(out, *extra):
    return cli.main(
        [
            "plan",
            "--out",
            str(out),
            "--dataset-id",
            "clitest",
            "--pool-code",
            "130",
            "--role",
            "development",
            "--quotas",
            QUOTAS,
            *extra,
        ]
    )


def test_plan_writes_a_fresh_dataset_and_refuses_to_overwrite(tmp_path, capsys):
    assert plan(tmp_path / "d") == 0
    config = loads(read_bytes(tmp_path / "d" / "config.json"))
    assert config["dataset_id"] == "clitest" and config["quotas"]["broad"]["id"] == 2
    assert "plan_sha256" in capsys.readouterr().out
    assert plan(tmp_path / "d") == 1
    assert "not empty" in capsys.readouterr().err


def test_plan_refuses_protected_locations(capsys):
    target = cli.PROJECT_ROOT / "data" / "validation" / "m2_should_not_exist"
    assert plan(target) == 1
    assert "refusing to write inside data/validation" in capsys.readouterr().err
    assert not target.exists()


def test_predecessors_are_declared_from_their_own_files(tmp_path, capsys):
    assert plan(tmp_path / "first") == 0
    second = [
        "plan",
        "--out",
        str(tmp_path / "second"),
        "--dataset-id",
        "clitest2",
        "--pool-code",
        "131",
        "--role",
        "development",
        "--quotas",
        QUOTAS,
        "--predecessor",
        f"clitest={tmp_path / 'first'}",
    ]
    assert cli.main(second) == 0
    config = loads(read_bytes(tmp_path / "second" / "config.json"))
    assert config["predecessors"] == [
        {
            "dataset_id": "clitest",
            "config_id": loads(read_bytes(tmp_path / "first" / "config.json"))["config_id"],
            "plan_sha256": sha256(read_bytes(tmp_path / "first" / "plan" / "plan.json")),
        }
    ]
    assert (
        cli.main(
            [
                "plan",
                "--out",
                str(tmp_path / "x"),
                "--dataset-id",
                "clitest3",
                "--pool-code",
                "132",
                "--role",
                "development",
                "--quotas",
                QUOTAS,
                "--predecessor",
                "nonsense",
            ]
        )
        == 1
    )
    assert "DATASET_ID=PATH" in capsys.readouterr().err


def test_unfinished_datasets_do_not_validate(tmp_path, capsys):
    assert plan(tmp_path / "d") == 0
    assert cli.main(["validate", "--out", str(tmp_path / "d")]) != 0
