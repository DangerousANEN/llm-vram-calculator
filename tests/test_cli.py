# -*- coding: utf-8 -*-
"""CLI behaviour: usable happy paths, loud refusals, working migration."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]


def run(*args, cwd=None):
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT)
    env.pop("VRAM_CALC_API_KEY", None)
    return subprocess.run(
        [sys.executable, "-m", "vramcalc", *args],
        cwd=str(cwd or ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )


def test_models_lists_both_fixtures_with_revisions():
    res = run("models")
    assert res.returncode == 0, res.stderr
    assert "qwen2.5-7b-instruct" in res.stdout
    assert "qwen3-8b" in res.stdout
    assert "a09a35458c702b33eeacc393d103063234e8bc28" in res.stdout
    assert "b968826d9c46dd6066d109eabc6255188de91218" in res.stdout
    assert "refused" in res.stdout


def test_models_json_is_machine_readable():
    res = run("models", "--json")
    data = json.loads(res.stdout)
    assert [m["id"] for m in data["models"]] == [
        "qwen2.5-7b-instruct",
        "qwen3-8b",
        "qwen3-14b",
        "qwen3-4b",
    ]
    assert data["catalog"]["data_source"] == "huggingface_hub_public_api"


def test_human_calc_output_states_units_and_limits():
    res = run("calc", "--model", "qwen2.5-7b-instruct", "--quant", "q4_k_m", "--ctx", "8192")
    assert res.returncode == 0, res.stderr
    out = res.stdout
    assert "GiB" in out
    assert "4683073632 bytes" in out
    assert "469762048" in out
    assert "NOT measured VRAM" in out
    assert "3922749440" not in out  # old wrong heuristic total, must be gone
    assert "limits:" in out


def test_calc_json_matches_core_numbers(qwen3):
    from vramcalc.core import compute_ledger

    res = run("calc", "--model", "qwen3-8b", "--quant", "bf16", "--ctx", "32768", "--batch", "2", "--json")
    assert res.returncode == 0, res.stderr
    data = json.loads(res.stdout)
    expected = compute_ledger(qwen3, "bf16", 32768, 2).to_dict()
    assert data["kv_cache"]["bytes"] == expected["kv_cache"]["bytes"] == 9_663_676_416
    assert data["ledger_total"]["bytes"] == expected["ledger_total"]["bytes"]
    assert data["ledger_total"]["is_fit_guarantee"] is False


def test_convenience_mode_without_subcommand():
    res = run("--model", "qwen2.5-7b-instruct", "--ctx", "4096")
    assert res.returncode == 0, res.stderr
    assert "Memory ledger" in res.stdout


def test_json_first_convenience_mode_is_not_misparsed():
    """`--json` is a documented flag at both levels; putting it first must not
    turn the model id into an argparse 'invalid choice' error.

    Regression guard for the convenience shim: it prepends `calc` for every
    leading option except `--json`, so `--json --model X` used to die with
    "argument cmd: invalid choice: 'X'" and no hint about the real problem.
    """
    res = run("--json", "--model", "qwen3-8b", "--ctx", "4096")
    assert res.returncode == 0, res.stderr
    data = json.loads(res.stdout)
    assert data["model_id"] == "qwen3-8b"
    assert data["context"] == 4096
    # a subcommand after --json must keep working exactly as before
    models = run("--json", "models")
    assert models.returncode == 0, models.stderr
    assert json.loads(models.stdout)["catalog"]["data_source"] == "huggingface_hub_public_api"


def test_missing_model_is_a_clear_error():
    res = run("calc", "--quant", "q4_k_m", "--ctx", "8192")
    assert res.returncode == 2
    assert "missing_model" in res.stderr
    assert "models" in res.stderr


def test_unknown_model_is_refused():
    res = run("calc", "--model", "llama-3-70b", "--ctx", "8192")
    assert res.returncode == 2
    assert "unknown_model" in res.stderr
    assert "qwen3-8b" in res.stderr


def test_legacy_params_mode_is_refused_with_migration():
    res = run("calc", "--params", "7", "--quant", "q4_k_m", "--ctx", "8192")
    assert res.returncode == 2
    assert "legacy_params_removed" in res.stderr
    assert "--model" in res.stderr
    assert "heuristic" in res.stderr.lower()


def test_legacy_heuristic_requires_explicit_opt_in_and_is_labelled():
    res = run("calc", "--params", "7", "--quant", "q4_k_m", "--ctx", "8192", "--legacy-heuristic")
    assert res.returncode == 0, res.stderr
    assert "NOT CONFIG-GROUNDED" in res.stdout
    assert "HEURISTIC" in res.stdout.upper()
    assert "migrate:" in res.stdout


def test_legacy_heuristic_json_is_flagged():
    res = run("calc", "--params", "7", "--legacy-heuristic", "--json")
    data = json.loads(res.stdout)
    assert data["config_grounded"] is False
    assert data["mode"] == "legacy_heuristic"


def test_legacy_heuristic_honours_a_manual_overhead_bound():
    """An explicit --overhead-gib must never be accepted and then dropped."""
    res = run(
        "calc", "--params", "7", "--quant", "q4_k_m", "--ctx", "8192",
        "--legacy-heuristic", "--overhead-gib", "2", "--json",
    )
    assert res.returncode == 0, res.stderr
    data = json.loads(res.stdout)
    assert data["manual_overhead_gib"] == 2.0
    assert data["manual_overhead_bytes"] == 2 * 1024 ** 3
    assert data["total_with_overhead_gib"] == pytest.approx(data["total_gib"] + 2.0, abs=1e-4)
    assert any("manual overhead" in a.lower() for a in data["assumptions"])

    human = run(
        "calc", "--params", "7", "--quant", "q4_k_m", "--ctx", "8192",
        "--legacy-heuristic", "--overhead-gib", "2",
    )
    assert human.returncode == 0, human.stderr
    assert "2.000 GiB" in human.stdout
    assert "manual overhead" in human.stdout.lower()
    # ... and the same command without the bound must print something different
    plain = run("calc", "--params", "7", "--quant", "q4_k_m", "--ctx", "8192", "--legacy-heuristic")
    assert "manual overhead" not in plain.stdout.lower()
    assert "2.000 GiB" not in plain.stdout


def test_legacy_heuristic_reports_the_kv_dtype_it_used():
    res = run("calc", "--params", "7", "--legacy-heuristic", "--kv-dtype", "bf16", "--json")
    assert res.returncode == 0, res.stderr
    data = json.loads(res.stdout)
    assert data["kv_dtype"] == "bf16"
    assert data["kv_bytes_per_element"] == 2
    human = run("calc", "--params", "7", "--legacy-heuristic", "--kv-dtype", "bf16")
    assert human.returncode == 0, human.stderr
    assert "bf16" in human.stdout


def test_legacy_human_output_names_context_and_sequences_it_used():
    """--ctx and --batch change the KV number by design; the human report must
    name the values it used, otherwise two outputs 4x apart look identical apart
    from the total. JSON already carries context/batch; the text did not."""
    res = run("calc", "--params", "7", "--legacy-heuristic", "--ctx", "4096", "--batch", "4")
    assert res.returncode == 0, res.stderr
    assert "4096 tokens" in res.stdout
    assert "4 sequence(s)" in res.stdout

    plain = run("calc", "--params", "7", "--legacy-heuristic", "--ctx", "4096")
    assert plain.returncode == 0, plain.stderr
    assert "4096 tokens" in plain.stdout
    assert "1 sequence(s)" in plain.stdout


def test_legacy_heuristic_refuses_an_out_of_range_overhead():
    res = run("calc", "--params", "7", "--legacy-heuristic", "--overhead-gib", "5000")
    assert res.returncode == 2
    assert "invalid_overhead" in res.stderr


def test_legacy_heuristic_refuses_a_nonfinite_overhead():
    res = run("calc", "--params", "7", "--legacy-heuristic", "--overhead-gib", "nan")
    assert res.returncode == 2
    assert "nonfinite_overhead" in res.stderr


def test_mla_flag_is_refused():
    res = run("calc", "--params", "671", "--mla", "--legacy-heuristic", "--ctx", "32768")
    assert res.returncode == 2
    assert "mla_not_supported" in res.stderr


def test_kv_quant_flag_is_refused():
    res = run("calc", "--model", "qwen3-8b", "--kv-quant", "fp8", "--ctx", "8192")
    assert res.returncode == 2
    assert "unsupported_kv_dtype" in res.stderr
    assert "fp16" in res.stderr


def test_offload_flag_is_refused():
    res = run("calc", "--model", "qwen3-8b", "--ctx", "8192", "--cpu-offload-gib", "4")
    assert res.returncode == 2
    assert "offload_unsupported" in res.stderr


def test_context_beyond_model_max_is_refused():
    res = run("calc", "--model", "qwen2.5-7b-instruct", "--ctx", "131072")
    assert res.returncode == 2
    assert "context_exceeds_model_max" in res.stderr


@pytest.mark.parametrize("args", [["--ctx", "0"], ["--ctx", "-5"], ["--batch", "0"], ["--batch", "9999"]])
def test_invalid_numeric_input_is_refused(args):
    res = run("calc", "--model", "qwen2.5-7b-instruct", *args)
    assert res.returncode == 2
    assert "invalid" in res.stderr or "too_large" in res.stderr


def test_json_error_output_is_parseable():
    res = run("calc", "--model", "qwen2.5-7b-instruct", "--quant", "fp8", "--json")
    assert res.returncode == 2
    payload = json.loads(res.stdout)
    assert payload["error"] == "unsupported_quant"
    assert payload["details"]["published"]


def test_version_flag():
    from vramcalc import __version__

    res = run("--version")
    assert res.returncode == 0
    assert __version__ in res.stdout


def test_legacy_script_shim_still_runs_with_migration_notice():
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT)
    res = subprocess.run(
        [sys.executable, str(ROOT / "vram_calc.py"), "calc", "--model", "qwen3-8b", "--ctx", "8192"],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert res.returncode == 0, res.stderr
    assert "deprecated" in res.stderr
    assert "Memory ledger" in res.stdout


def test_help_mentions_units_and_examples():
    res = run("--help")
    assert res.returncode == 0
    assert "GiB" in res.stdout
    assert "python -m vramcalc calc" in res.stdout

# --- P1-17: explicit flags must never be silently dropped -------------------
# The legacy migration mode is the one place where two ways of naming a model
# meet (--params for the guessed heuristic, --model for a catalogue id). A run
# that passes BOTH used to exit 0 and ignore --model completely: the human
# output never mentioned the model and even an unknown id such as
# `--model NOT-A-MODEL` was accepted. That is the same honesty class as
# P1-16 (--overhead-gib/--kv-dtype dropped in this mode): an argument the user
# typed is silently discarded, so the printed number answers a question the
# user did not ask.


def test_legacy_heuristic_refuses_a_model_id_instead_of_ignoring_it():
    """--params and --model contradict each other; refuse, never drop one."""
    res = run(
        "calc", "--params", "7", "--legacy-heuristic",
        "--model", "qwen3-8b", "--ctx", "8192",
    )
    assert res.returncode == 2, res.stdout + res.stderr
    assert "conflicting_model_and_params" in res.stderr
    # the refusal must name both inputs and point at the two valid commands
    assert "qwen3-8b" in res.stderr
    assert "--params" in res.stderr and "--model" in res.stderr
    assert "legacy-heuristic" in res.stderr


def test_legacy_heuristic_conflict_is_refused_in_json_mode_too():
    res = run(
        "calc", "--params", "7", "--legacy-heuristic",
        "--model", "qwen3-8b", "--ctx", "8192", "--json",
    )
    assert res.returncode == 2, res.stdout + res.stderr
    payload = json.loads(res.stdout)
    assert payload["error"] == "conflicting_model_and_params"
    assert payload["details"]["model"] == "qwen3-8b"
    assert payload["details"]["params_b"] == 7.0


def test_legacy_heuristic_rejects_even_an_unknown_model_instead_of_ignoring_it():
    """A typo in --model must not silently turn into a heuristic answer."""
    res = run(
        "calc", "--params", "7", "--legacy-heuristic",
        "--model", "NOT-A-MODEL", "--ctx", "8192",
    )
    assert res.returncode == 2, res.stdout + res.stderr
    assert "conflicting_model_and_params" in res.stderr
    assert "NOT-A-MODEL" in res.stderr


def test_legacy_heuristic_without_model_still_runs():
    """The documented migration path (--params + --legacy-heuristic only) stays usable."""
    res = run("calc", "--params", "7", "--quant", "q4_k_m", "--ctx", "8192", "--legacy-heuristic")
    assert res.returncode == 0, res.stderr
    assert "NOT CONFIG-GROUNDED" in res.stdout


def test_legacy_heuristic_reports_allow_estimate_as_meaningless_not_ignored():
    """--allow-estimate cannot apply to the legacy table; say so instead of dropping it."""
    res = run(
        "calc", "--params", "7", "--legacy-heuristic",
        "--allow-estimate", "--ctx", "8192", "--json",
    )
    assert res.returncode == 2, res.stdout + res.stderr
    payload = json.loads(res.stdout)
    assert payload["error"] == "irrelevant_flag_for_legacy_mode"
    assert payload["details"]["flag"] == "--allow-estimate"


# --- P1-18: --legacy-heuristic without --params was accepted and dropped ----
# The mode selection lives in two flags: --params picks the guessed heuristic,
# --model picks a catalogue ledger. `--legacy-heuristic --model qwen3-8b` (no
# --params) exited 0 and printed a normal ledger: the flag the user typed was
# never mentioned. `--legacy-heuristic` alone answered `missing_model`, which
# blames the missing model instead of the missing --params.


def test_legacy_heuristic_without_params_is_refused_not_ignored():
    res = run("calc", "--legacy-heuristic", "--model", "qwen3-8b", "--ctx", "8192")
    assert res.returncode == 2, res.stdout + res.stderr
    assert "legacy_heuristic_requires_params" in res.stderr
    assert "--params" in res.stderr
    # it must not have printed a ledger while refusing
    assert "LEDGER TOTAL" not in res.stdout
    assert "Memory ledger" not in res.stdout


def test_legacy_heuristic_alone_names_the_missing_flag_not_the_model():
    res = run("calc", "--legacy-heuristic", "--quant", "q4_k_m", "--ctx", "8192")
    assert res.returncode == 2, res.stdout + res.stderr
    assert "legacy_heuristic_requires_params" in res.stderr
    assert "missing_model" not in res.stderr


def test_legacy_heuristic_without_params_is_refused_in_json_mode_too():
    res = run(
        "calc", "--legacy-heuristic", "--model", "qwen3-8b",
        "--ctx", "8192", "--json",
    )
    assert res.returncode == 2, res.stdout + res.stderr
    payload = json.loads(res.stdout)
    assert payload["error"] == "legacy_heuristic_requires_params"
    assert payload["details"]["flag"] == "--legacy-heuristic"
    assert payload["details"]["required"] == "--params"


# --- P1-20: the CLI called an fp16 SIZE EQUIVALENT an exact official file ----
# The web UI has always badged fp16 as "size equivalent" (no separate FP16 file
# exists at the pinned revision: the shards are bfloat16 at 2 bytes/element).
# The CLI printed the raw machine token `official_safetensors_size_equivalent`
# in the human report, `estimated: false` in JSON (which reads as "exact
# official file" to any script that branches on it), and `models` listed fp16
# under the header "exact quantisations". Same asset, two different honesty
# levels - the CLI must not claim a file that does not exist.


def test_fp16_ledger_says_size_equivalent_in_human_output():
    res = run("calc", "--model", "qwen2.5-7b-instruct", "--quant", "fp16", "--ctx", "8192")
    assert res.returncode == 0, res.stderr
    out = res.stdout
    assert "SIZE EQUIVALENT" in out
    assert "not a separate" in out.lower()
    # a human report must not leak the internal machine token as its explanation
    assert "official_safetensors_size_equivalent" not in out


def test_fp16_json_carries_size_equivalent_flag_without_claiming_exact_file():
    res = run("calc", "--model", "qwen2.5-7b-instruct", "--quant", "fp16", "--ctx", "8192", "--json")
    assert res.returncode == 0, res.stderr
    payload = json.loads(res.stdout)
    weights = payload["weights"]
    assert weights["size_equivalent"] is True
    # it is not an estimate either - it is the official bf16 size, relabelled
    assert weights["estimated"] is False
    assert any("size equivalent" in n.lower() for n in payload["notes"])


def test_exact_gguf_quant_is_not_flagged_as_size_equivalent():
    res = run("calc", "--model", "qwen2.5-7b-instruct", "--quant", "q4_k_m", "--ctx", "8192", "--json")
    assert res.returncode == 0, res.stderr
    weights = json.loads(res.stdout)["weights"]
    assert weights["size_equivalent"] is False
    assert weights["estimated"] is False


def test_models_separates_exact_files_from_size_equivalents():
    res = run("models")
    assert res.returncode == 0, res.stderr
    exact_lines = [ln for ln in res.stdout.splitlines() if "exact official file" in ln.lower()]
    assert exact_lines, res.stdout
    # fp16 has no file of its own: it must never sit on the exact-files line
    assert all("fp16" not in ln for ln in exact_lines), exact_lines
    assert any("size equivalent" in ln.lower() and "fp16" in ln for ln in res.stdout.splitlines())
    assert "exact quantisations" not in res.stdout


# --- 2.1.8: a closed stdout pipe must not turn into a traceback ------------
# `python -m vramcalc models --json | head -2` is an ordinary way to read the
# catalogue, but the CLI died with `BrokenPipeError: [Errno 32] Broken pipe`
# and exit code 1 the moment the reader closed the pipe early. A traceback on
# stderr and a non-zero exit read like a broken tool, and any `| head` in a
# Makefile, CI step or shell pipeline turns into a failure.
#
# The read end is closed BEFORE the child writes, which is what makes the write
# fail deterministically: reading a few bytes first would let the whole 27 KB
# answer fit into the 64 KB pipe buffer and hide the defect (that is exactly
# why the first version of these tests passed on the broken code).


def _run_with_closed_stdout(args):
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT)
    proc = subprocess.Popen(
        [sys.executable, "-m", "vramcalc", *args],
        cwd=str(ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    proc.stdout.close()  # no reader left: every further write gets EPIPE
    err = proc.stderr.read()
    proc.stderr.close()
    rc = proc.wait(timeout=60)
    return rc, err


def test_models_json_survives_a_reader_that_closes_the_pipe():
    rc, err = _run_with_closed_stdout(["models", "--json"])
    assert "BrokenPipeError" not in err, err
    assert "Traceback" not in err, err
    # a truncated answer is not an error: the reader simply stopped early
    assert rc == 0, (rc, err)


def test_models_human_output_survives_a_closed_pipe():
    rc, err = _run_with_closed_stdout(["models"])
    assert "BrokenPipe" not in err, err
    assert "Traceback" not in err, err
    assert rc == 0, (rc, err)


def test_calc_json_survives_a_closed_pipe():
    rc, err = _run_with_closed_stdout(["calc", "--model", "qwen3-8b", "--ctx", "8192", "--json"])
    assert "BrokenPipe" not in err, err
    assert "Traceback" not in err, err
    assert rc == 0, (rc, err)
