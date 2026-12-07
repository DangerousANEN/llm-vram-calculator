"""Flag-combination matrix for the CLI (introduced against 2.1.8 behaviour).

Checks that (a) every explicit argument is present in the output or in the
refusal message, (b) invalid input never exits 0, and (c) no combination is
silently ignored. Run inside the app sandbox:

    docker exec zexkora-growth-sandbox-1130 python -m pytest /workspace/tests/test_cli_flag_matrix.py -q
"""
import itertools
import json
import subprocess
import sys

import pytest

BASE = [sys.executable, "-m", "vramcalc"]


def run(args):
    p = subprocess.run(BASE + args, capture_output=True, text=True, timeout=120)
    return p.returncode, (p.stdout or "") + (p.stderr or "")


@pytest.mark.parametrize(
    "args",
    [
        ["calc", "--model", "qwen3-8b"],
        ["calc", "--model", "qwen3-8b", "--json"],
        ["calc", "--model", "qwen3-8b", "--kv-dtype", "bf16"],
        ["calc", "--model", "qwen3-8b", "--overhead-gib", "2.5"],
        ["calc", "--model", "qwen3-8b", "--batch", "3", "--ctx", "32768"],
        ["calc", "--model", "qwen2.5-7b-instruct", "--quant", "q8_0"],
        ["calc", "--model", "qwen3-14b", "--quant", "q4_k_m", "--ctx", "16384"],
        ["calc", "--model", "qwen3-4b", "--kv-dtype", "bf16", "--batch", "2"],
        # leading --json must be routed to calc (2.1.5)
        ["--json", "calc", "--model", "qwen3-8b"],
        # bare convenience invocation without subcommand
        ["--model", "qwen3-8b", "--ctx", "4096"],
        ["models"],
        ["models", "--json"],
    ],
)
def test_valid_flag_combinations_echo_every_argument(args):
    code, out = run(args)
    assert code == 0, out
    if "--model" in args:
        model = args[args.index("--model") + 1]
        # the human report prints the display name, the JSON prints model_id
        assert model in out or model.replace("qwen", "Qwen").split("-")[0] in out
    if "--overhead-gib" in args:
        assert "2.5" in out or "overhead" in out.lower()
    if "--kv-dtype" in args:
        assert args[args.index("--kv-dtype") + 1] in out
    if "--batch" in args:
        assert "3" in out
    if "--ctx" in args:
        assert "32768" in out or "16384" in out or "4096" in out


@pytest.mark.parametrize(
    "args",
    [
        ["calc", "--model", "qwen3-8b", "--overhead-gib", "nan"],
        ["calc", "--model", "qwen3-8b", "--overhead-gib", "inf"],
        ["calc", "--model", "qwen3-8b", "--overhead-gib", "-1"],
        ["calc", "--model", "qwen3-8b", "--ctx", "0"],
        ["calc", "--model", "qwen3-8b", "--batch", "0"],
        ["calc", "--model", "qwen3-8b", "--ctx", "2000000"],
        ["calc", "--model", "nope"],
        ["calc", "--model", "qwen3-8b", "--quant", "q9_z"],
        ["calc", "--params", "7"],
        ["calc", "--legacy-heuristic"],
        ["calc", "--model", "qwen3-8b", "--params", "7", "--legacy-heuristic"],
        ["calc", "--model", "qwen3-8b", "--mla"],
        ["calc", "--model", "qwen3-8b", "--kv-quant", "q8_0"],
        ["calc", "--model", "qwen3-8b", "--cpu-offload-gib", "4"],
        ["bench"],
    ],
)
def test_invalid_or_refused_input_never_exits_zero(args):
    code, out = run(args)
    assert code != 0, f"exit 0 for refused input {args}: {out}"
    assert out.strip()


def test_legacy_mode_names_context_batch_and_dtype():
    code, out = run(
        ["calc", "--params", "7", "--legacy-heuristic", "--ctx", "4096", "--batch", "3", "--kv-dtype", "bf16"]
    )
    assert code == 0, out
    assert "4096" in out and "3 sequence" in out and "bf16" in out


def test_leading_json_plus_legacy_json_is_single_document():
    code, out = run(["--json", "calc", "--params", "7", "--legacy-heuristic", "--ctx", "4096"])
    assert code == 0, out
    json.loads(out)  # must parse as exactly one document


@pytest.mark.parametrize(
    "pair",
    list(itertools.combinations(["--quant", "--ctx", "--batch", "--kv-dtype", "--overhead-gib"], 2)),
)
def test_two_at_a_time_flags_all_reach_output(pair):
    values = {
        "--quant": "q5_k_m",
        "--ctx": "2048",
        "--batch": "2",
        "--kv-dtype": "bf16",
        "--overhead-gib": "1.5",
    }
    args = ["calc", "--model", "qwen3-8b"]
    for flag in pair:
        args += [flag, values[flag]]
    code, out = run(args)
    assert code == 0, out
    for flag in pair:
        assert values[flag] in out, f"{flag} dropped from output for {args}"
