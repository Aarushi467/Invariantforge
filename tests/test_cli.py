"""Focused tests for the ``invariantforge`` CLI."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

import invariantforge.cli as cli_module
from invariantforge.artifacts import (
    load_failure_artifact,
    replay_failure_artifact,
    save_failure_artifact,
)
from invariantforge.cli import main
from invariantforge.scenarios import (
    buggy_timeout_payment_scenario,
    constrained_inventory_scenario,
    idempotent_payment_scenario,
    run_scenario,
)


def _write_double_charge_artifact(tmp_path: Path) -> Path:
    result = run_scenario(
        buggy_timeout_payment_scenario(),
        max_examples=60,
        stateful_step_count=25,
        derandomize=True,
    )
    assert result.passed is False
    assert result.failure_report is not None
    artifact_path = tmp_path / "double_charge.json"
    save_failure_artifact(result.failure_report, artifact_path)
    return artifact_path


def test_cli_scenarios_lists_supported_built_in_scenarios(
    capsys: pytest.CaptureFixture[str],
) -> None:
    exit_code = main(["scenarios"])
    captured = capsys.readouterr()

    assert exit_code == 0
    assert captured.err == ""
    for factory in (
        buggy_timeout_payment_scenario,
        idempotent_payment_scenario,
        constrained_inventory_scenario,
    ):
        scenario = factory()
        assert scenario.name in captured.out
        assert scenario.description in captured.out


def test_cli_replay_passes_and_returns_zero(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    artifact_path = _write_double_charge_artifact(tmp_path)

    exit_code = main(
        ["replay", str(artifact_path), "--scenario", "idempotent_payment"]
    )
    captured = capsys.readouterr()

    assert exit_code == 0
    assert captured.err == ""
    assert "idempotent_payment" in captured.out
    assert "PASS" in captured.out
    assert "Steps executed:" in captured.out


def test_cli_replay_fails_returns_one_and_prints_failure_details(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    artifact_path = _write_double_charge_artifact(tmp_path)

    exit_code = main(
        ["replay", str(artifact_path), "--scenario", "buggy_timeout_payment"]
    )
    captured = capsys.readouterr()

    assert exit_code == 1
    assert captured.err == ""
    assert "buggy_timeout_payment" in captured.out
    assert "FAIL" in captured.out
    assert "Steps executed:" in captured.out
    assert "no_duplicate_order_charges" in captured.out
    assert "charged 2 times" in captured.out


def test_cli_replay_requires_explicit_scenario_option(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    artifact_path = _write_double_charge_artifact(tmp_path)

    exit_code = main(["replay", str(artifact_path)])
    captured = capsys.readouterr()

    assert exit_code == 2
    assert "--scenario" in captured.err


def test_cli_replay_unknown_scenario_returns_two(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    artifact_path = _write_double_charge_artifact(tmp_path)

    exit_code = main(
        ["replay", str(artifact_path), "--scenario", "does_not_exist"]
    )
    captured = capsys.readouterr()

    assert exit_code == 2
    assert "does_not_exist" in captured.err
    assert "buggy_timeout_payment" in captured.err


def test_cli_replay_missing_unreadable_and_malformed_artifacts_return_two(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Missing file
    missing_path = tmp_path / "missing.json"
    assert main(["replay", str(missing_path), "--scenario", "idempotent_payment"]) == 2
    assert capsys.readouterr().err != ""

    # Unreadable path (directory instead of file)
    assert main(["replay", str(tmp_path), "--scenario", "idempotent_payment"]) == 2
    assert capsys.readouterr().err != ""

    # Malformed JSON
    corrupt_path = tmp_path / "corrupt.json"
    corrupt_path.write_text("{not valid json", encoding="utf-8")
    assert main(["replay", str(corrupt_path), "--scenario", "idempotent_payment"]) == 2
    err = capsys.readouterr().err
    assert "Invalid JSON" in err

    # Valid JSON with unsupported schema version
    bad_schema_path = tmp_path / "bad_schema.json"
    bad_schema_path.write_text(
        json.dumps({"schema_version": "9.9"}),
        encoding="utf-8",
    )
    assert main(["replay", str(bad_schema_path), "--scenario", "idempotent_payment"]) == 2
    assert capsys.readouterr().err != ""


def test_installed_console_script_entrypoint(tmp_path: Path) -> None:
    cli_bin = Path(sys.executable).parent / "invariantforge"
    assert cli_bin.exists(), f"Expected installed console script at {cli_bin}"

    scenarios_proc = subprocess.run(
        [str(cli_bin), "scenarios"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert scenarios_proc.returncode == 0
    assert "buggy_timeout_payment" in scenarios_proc.stdout
    assert "idempotent_payment" in scenarios_proc.stdout
    assert "constrained_inventory" in scenarios_proc.stdout

    artifact_path = _write_double_charge_artifact(tmp_path)

    fail_proc = subprocess.run(
        [
            str(cli_bin),
            "replay",
            str(artifact_path),
            "--scenario",
            "buggy_timeout_payment",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert fail_proc.returncode == 1
    assert "FAIL" in fail_proc.stdout
    assert "no_duplicate_order_charges" in fail_proc.stdout

    pass_proc = subprocess.run(
        [
            str(cli_bin),
            "replay",
            str(artifact_path),
            "--scenario",
            "idempotent_payment",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert pass_proc.returncode == 0
    assert "PASS" in pass_proc.stdout


def test_cli_replay_unexpected_runtime_error_returns_two(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    artifact_path = _write_double_charge_artifact(tmp_path)

    def _boom(*args: object, **kwargs: object) -> object:
        raise RuntimeError("simulated replay crash")

    monkeypatch.setattr(cli_module, "replay_failure_artifact", _boom)

    exit_code = main(
        ["replay", str(artifact_path), "--scenario", "idempotent_payment"]
    )
    captured = capsys.readouterr()

    assert exit_code == 2
    assert captured.out == ""
    assert "simulated replay crash" in captured.err


def test_cli_run_passing_scenario_returns_zero(
    capsys: pytest.CaptureFixture[str],
) -> None:
    exit_code = main(["run", "idempotent_payment"])
    captured = capsys.readouterr()

    assert exit_code == 0
    assert captured.err == ""
    assert "Scenario: idempotent_payment" in captured.out
    assert "Result: PASS" in captured.out
    assert "Exploration Metrics Summary" in captured.out


def test_cli_run_failing_scenario_returns_one_and_prints_failure_details(
    capsys: pytest.CaptureFixture[str],
) -> None:
    exit_code = main(["run", "buggy_timeout_payment"])
    captured = capsys.readouterr()

    assert exit_code == 1
    assert captured.err == ""
    assert "Scenario: buggy_timeout_payment" in captured.out
    assert "Result: FAIL" in captured.out
    assert "Violated invariant: no_duplicate_order_charges" in captured.out
    assert "Failure message:" in captured.out
    assert "Exploration Metrics Summary" in captured.out


def test_cli_run_unknown_scenario_returns_two(
    capsys: pytest.CaptureFixture[str],
) -> None:
    exit_code = main(["run", "does_not_exist"])
    captured = capsys.readouterr()

    assert exit_code == 2
    assert captured.out == ""
    assert "does_not_exist" in captured.err
    assert "buggy_timeout_payment" in captured.err


def test_cli_run_failure_with_artifact_creates_replayable_artifact(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    artifact_path = tmp_path / "artifacts" / "double_charge.json"

    exit_code = main(
        ["run", "buggy_timeout_payment", "--artifact", str(artifact_path)]
    )
    captured = capsys.readouterr()

    assert exit_code == 1
    assert captured.err == ""
    assert artifact_path.exists()
    assert f"Saved artifact: {artifact_path}" in captured.out

    loaded = load_failure_artifact(artifact_path)
    assert loaded.scenario_name == "buggy_timeout_payment"
    assert loaded.violated_invariant == "no_duplicate_order_charges"
    assert len(loaded.operations) > 0

    buggy_replay = replay_failure_artifact(loaded, buggy_timeout_payment_scenario())
    assert buggy_replay.passed is False
    assert buggy_replay.failure is not None
    assert (
        buggy_replay.failure.violated_invariant.invariant_name
        == "no_duplicate_order_charges"
    )

    fixed_replay = replay_failure_artifact(loaded, idempotent_payment_scenario())
    assert fixed_replay.passed is True

    # Also confirm the saved artifact works directly with `invariantforge replay`.
    assert (
        main(["replay", str(artifact_path), "--scenario", "buggy_timeout_payment"])
        == 1
    )
    capsys.readouterr()
    assert (
        main(["replay", str(artifact_path), "--scenario", "idempotent_payment"])
        == 0
    )
    capsys.readouterr()


def test_cli_run_passing_scenario_does_not_create_artifact(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    artifact_path = tmp_path / "should_not_exist.json"

    exit_code = main(
        ["run", "idempotent_payment", "--artifact", str(artifact_path)]
    )
    captured = capsys.readouterr()

    assert exit_code == 0
    assert captured.err == ""
    assert not artifact_path.exists()
    assert "Saved artifact:" not in captured.out


def test_cli_run_json_output_passing_and_failing(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    pass_exit = main(["run", "idempotent_payment", "--json"])
    pass_captured = capsys.readouterr()

    assert pass_exit == 0
    assert pass_captured.err == ""
    pass_payload = json.loads(pass_captured.out)
    assert pass_payload["scenario"] == "idempotent_payment"
    assert pass_payload["passed"] is True
    assert pass_payload["status"] == "PASS"
    assert pass_payload["failure"] is None
    assert isinstance(pass_payload["metrics"], dict)
    assert pass_payload["metrics"]["runs"] > 0
    assert pass_payload["metrics"]["total_steps"] > 0
    assert "artifact_path" not in pass_payload

    artifact_path = tmp_path / "buggy_json_artifact.json"
    fail_exit = main(
        [
            "run",
            "buggy_timeout_payment",
            "--artifact",
            str(artifact_path),
            "--json",
        ]
    )
    fail_captured = capsys.readouterr()

    assert fail_exit == 1
    assert fail_captured.err == ""
    assert artifact_path.exists()
    fail_payload = json.loads(fail_captured.out)
    assert fail_payload["scenario"] == "buggy_timeout_payment"
    assert fail_payload["passed"] is False
    assert fail_payload["status"] == "FAIL"
    assert isinstance(fail_payload["failure"], dict)
    assert (
        fail_payload["failure"]["violated_invariant"]["invariant_name"]
        == "no_duplicate_order_charges"
    )
    assert isinstance(fail_payload["metrics"], dict)
    assert fail_payload["metrics"]["runs"] > 0
    assert fail_payload["artifact_path"] == str(artifact_path)


def test_cli_run_unexpected_runtime_error_returns_two(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def _boom(*args: object, **kwargs: object) -> object:
        raise RuntimeError("simulated run crash")

    monkeypatch.setattr(cli_module, "run_scenario", _boom)

    exit_code = main(["run", "idempotent_payment"])
    captured = capsys.readouterr()

    assert exit_code == 2
    assert captured.out == ""
    assert "simulated run crash" in captured.err


def test_cli_run_artifact_save_error_returns_two(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Passing an existing directory path as --artifact triggers an OSError on write.
    exit_code = main(
        ["run", "buggy_timeout_payment", "--artifact", str(tmp_path)]
    )
    captured = capsys.readouterr()

    assert exit_code == 2
    assert captured.out == ""
    assert "Failed to save failure artifact" in captured.err


def test_cli_run_same_seed_and_examples_reproduces_identical_failing_sequence(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    artifact_one = tmp_path / "run1.json"
    artifact_two = tmp_path / "run2.json"

    exit_one = main(
        [
            "run",
            "buggy_timeout_payment",
            "--seed",
            "42",
            "--examples",
            "60",
            "--artifact",
            str(artifact_one),
            "--json",
        ]
    )
    captured_one = capsys.readouterr()

    exit_two = main(
        [
            "run",
            "buggy_timeout_payment",
            "--seed",
            "42",
            "--examples",
            "60",
            "--artifact",
            str(artifact_two),
            "--json",
        ]
    )
    captured_two = capsys.readouterr()

    assert exit_one == 1
    assert exit_two == 1
    assert captured_one.err == ""
    assert captured_two.err == ""

    payload_one = json.loads(captured_one.out)
    payload_two = json.loads(captured_two.out)

    assert payload_one["settings"] == {"examples": 60, "seed": 42, "steps": 25}
    assert payload_two["settings"] == {"examples": 60, "seed": 42, "steps": 25}
    assert payload_one["failure"] == payload_two["failure"]
    assert payload_one["failure"]["violated_invariant"]["invariant_name"] == (
        "no_duplicate_order_charges"
    )
    assert payload_one["failure"]["violated_invariant"]["message"] == (
        payload_two["failure"]["violated_invariant"]["message"]
    )
    assert payload_one["failure"]["violated_invariant"]["details"] == (
        payload_two["failure"]["violated_invariant"]["details"]
    )
    assert payload_one["failure"]["all_violations"] == (
        payload_two["failure"]["all_violations"]
    )
    assert payload_one["failure"]["final_state"] == payload_two["failure"]["final_state"]
    assert payload_one["failure"]["operation_sequence"] == (
        payload_two["failure"]["operation_sequence"]
    )

    loaded_one = load_failure_artifact(artifact_one)
    loaded_two = load_failure_artifact(artifact_two)
    assert loaded_one.operations == loaded_two.operations
    assert loaded_one.to_dict() == loaded_two.to_dict()
    assert loaded_one.violated_invariant == "no_duplicate_order_charges"


def test_cli_run_omitted_seed_generates_and_reports_reproducible_seed(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fixed_seed = 0x123456789ABCDEF0
    randbits_calls: list[int] = []
    forwarded_calls: list[dict[str, object]] = []
    real_run_scenario = cli_module.run_scenario

    def _fake_randbits(k: int) -> int:
        randbits_calls.append(k)
        return fixed_seed

    def _spy_run_scenario(scenario: object, **kwargs: object) -> object:
        forwarded_calls.append(dict(kwargs))
        return real_run_scenario(scenario, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(cli_module.secrets, "randbits", _fake_randbits)
    monkeypatch.setattr(cli_module, "run_scenario", _spy_run_scenario)

    # Human-readable output generates one 64-bit seed, passes it to run_scenario(),
    # and prints it alongside the examples count.
    human_exit = main(["run", "buggy_timeout_payment", "--examples", "60"])
    human_captured = capsys.readouterr()

    assert human_exit == 1
    assert human_captured.err == ""
    assert randbits_calls == [64]
    assert forwarded_calls == [
        {"max_examples": 60, "stateful_step_count": 25, "seed": fixed_seed}
    ]
    assert f"Seed: {fixed_seed}" in human_captured.out
    assert "Examples: 60" in human_captured.out
    assert "Steps: 25" in human_captured.out

    # JSON output generates one 64-bit seed, passes it to run_scenario(), reports it
    # in settings, and rerunning with that explicit seed reproduces the full failure.
    randbits_calls.clear()
    forwarded_calls.clear()

    initial_exit = main(["run", "buggy_timeout_payment", "--examples", "60", "--json"])
    initial_captured = capsys.readouterr()
    assert initial_exit == 1
    assert initial_captured.err == ""
    assert randbits_calls == [64]
    assert forwarded_calls == [
        {"max_examples": 60, "stateful_step_count": 25, "seed": fixed_seed}
    ]

    initial_payload = json.loads(initial_captured.out)
    assert initial_payload["settings"] == {
        "examples": 60,
        "seed": fixed_seed,
        "steps": 25,
    }

    randbits_calls.clear()
    forwarded_calls.clear()

    rerun_exit = main(
        [
            "run",
            "buggy_timeout_payment",
            "--seed",
            str(fixed_seed),
            "--examples",
            "60",
            "--json",
        ]
    )
    rerun_captured = capsys.readouterr()
    assert rerun_exit == 1
    assert rerun_captured.err == ""
    assert randbits_calls == []
    assert forwarded_calls == [
        {"max_examples": 60, "stateful_step_count": 25, "seed": fixed_seed}
    ]

    rerun_payload = json.loads(rerun_captured.out)
    assert rerun_payload["settings"] == {
        "examples": 60,
        "seed": fixed_seed,
        "steps": 25,
    }
    assert rerun_payload["failure"] == initial_payload["failure"]


def test_cli_run_examples_and_seed_are_forwarded_to_run_scenario(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    recorded_kwargs: dict[str, object] = {}
    real_run_scenario = cli_module.run_scenario

    def _spy(scenario: object, **kwargs: object) -> object:
        recorded_kwargs.update(kwargs)
        return real_run_scenario(scenario, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(cli_module, "run_scenario", _spy)

    exit_code = main(
        ["run", "idempotent_payment", "--seed", "12345", "--examples", "5", "--json"]
    )
    captured = capsys.readouterr()

    assert exit_code == 0
    assert captured.err == ""
    assert recorded_kwargs == {
        "max_examples": 5,
        "stateful_step_count": 25,
        "seed": 12345,
    }

    payload = json.loads(captured.out)
    assert payload["passed"] is True
    assert payload["settings"] == {"examples": 5, "seed": 12345, "steps": 25}


def test_cli_run_explicit_steps_forwarded_and_reported_in_text_and_json(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    forwarded_calls: list[dict[str, object]] = []
    real_run_scenario = cli_module.run_scenario

    def _spy(scenario: object, **kwargs: object) -> object:
        forwarded_calls.append(dict(kwargs))
        return real_run_scenario(scenario, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(cli_module, "run_scenario", _spy)

    text_exit = main(
        [
            "run",
            "idempotent_payment",
            "--seed",
            "42",
            "--examples",
            "5",
            "--steps",
            "12",
        ]
    )
    text_captured = capsys.readouterr()

    assert text_exit == 0
    assert text_captured.err == ""
    assert forwarded_calls == [
        {"max_examples": 5, "stateful_step_count": 12, "seed": 42}
    ]
    assert "Seed: 42" in text_captured.out
    assert "Examples: 5" in text_captured.out
    assert "Steps: 12" in text_captured.out
    assert "Result: PASS" in text_captured.out

    forwarded_calls.clear()

    json_exit = main(
        [
            "run",
            "idempotent_payment",
            "--seed",
            "42",
            "--examples",
            "5",
            "--steps",
            "12",
            "--json",
        ]
    )
    json_captured = capsys.readouterr()

    assert json_exit == 0
    assert json_captured.err == ""
    assert forwarded_calls == [
        {"max_examples": 5, "stateful_step_count": 12, "seed": 42}
    ]
    payload = json.loads(json_captured.out)
    assert payload["passed"] is True
    assert payload["settings"] == {"examples": 5, "seed": 42, "steps": 12}


def test_cli_run_omitted_steps_defaults_to_25(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    forwarded_calls: list[dict[str, object]] = []
    real_run_scenario = cli_module.run_scenario

    def _spy(scenario: object, **kwargs: object) -> object:
        forwarded_calls.append(dict(kwargs))
        return real_run_scenario(scenario, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(cli_module, "run_scenario", _spy)

    text_exit = main(
        ["run", "idempotent_payment", "--seed", "42", "--examples", "5"]
    )
    text_captured = capsys.readouterr()
    assert text_exit == 0
    assert text_captured.err == ""
    assert forwarded_calls == [
        {"max_examples": 5, "stateful_step_count": 25, "seed": 42}
    ]
    assert "Steps: 25" in text_captured.out

    forwarded_calls.clear()

    json_exit = main(
        ["run", "idempotent_payment", "--seed", "42", "--examples", "5", "--json"]
    )
    json_captured = capsys.readouterr()
    assert json_exit == 0
    assert json_captured.err == ""
    assert forwarded_calls == [
        {"max_examples": 5, "stateful_step_count": 25, "seed": 42}
    ]
    payload = json.loads(json_captured.out)
    assert payload["settings"] == {"examples": 5, "seed": 42, "steps": 25}


@pytest.mark.parametrize(
    ("bad_args", "expected_err_substring"),
    [
        (["run", "idempotent_payment", "--examples", "0"], "--examples"),
        (["run", "idempotent_payment", "--examples", "-1"], "--examples"),
        (["run", "idempotent_payment", "--examples", "abc"], "--examples"),
        (["run", "idempotent_payment", "--steps", "0"], "--steps"),
        (["run", "idempotent_payment", "--steps", "-1"], "--steps"),
        (["run", "idempotent_payment", "--steps", "abc"], "--steps"),
        (["run", "idempotent_payment", "--seed", "not-an-int"], "--seed"),
    ],
)
def test_cli_run_invalid_seed_examples_or_steps_returns_two(
    bad_args: list[str],
    expected_err_substring: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    exit_code = main(bad_args)
    captured = capsys.readouterr()

    assert exit_code == 2
    assert captured.out == ""
    assert expected_err_substring in captured.err
