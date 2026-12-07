# -*- coding: utf-8 -*-
"""2.1.9: the refusal hint must not contradict the flags the user already passed,
and two conflicting values for the same option must be refused, not silently
resolved by "last one wins".

Both cases were reachable on 2.1.8:
  * `calc --model qwen3-8b --allow-estimate --quant q9_z` exited 2 with
    "Add --allow-estimate to accept a labelled approximation for: fp8, q2_k, ..."
    — telling the user to add a flag that was already on the command line, and
    implying q9_z itself is estimable when it is not.
  * `calc --model qwen3-8b --model qwen3-4b` exited 0 and silently answered for
    qwen3-4b, so a copy-paste mistake produced a confident wrong ledger.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]


def run(*args):
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT)
    env.pop("VRAM_CALC_API_KEY", None)
    return subprocess.run(
        [sys.executable, "-m", "vramcalc", *args],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )


def test_allow_estimate_already_set_is_not_suggested_again():
    res = run("calc", "--model", "qwen3-8b", "--allow-estimate", "--quant", "q9_z")
    assert res.returncode == 2
    msg = res.stderr
    assert "Add --allow-estimate" not in msg, msg
    assert "already" in msg
    # the estimable list is still shown, so the user sees what WOULD work
    assert "q2_k" in msg
    # and the message names the quant that was actually rejected
    assert "q9_z" in msg


def test_allow_estimate_json_error_does_not_suggest_adding_the_flag():
    res = run("calc", "--model", "qwen3-8b", "--allow-estimate", "--quant", "q9_z", "--json")
    assert res.returncode == 2
    payload = json.loads(res.stdout)
    assert payload["error"] == "unsupported_quant"
    assert "Add --allow-estimate" not in payload["message"]
    assert payload["details"]["requested"] == "q9_z"
    assert payload["details"]["allow_estimate"] is True


def test_plain_unsupported_quant_still_offers_allow_estimate():
    """The 2.1.8 hint is correct when the flag is absent - keep that behaviour."""
    res = run("calc", "--model", "qwen3-8b", "--quant", "q2_k")
    assert res.returncode == 2
    assert "Add --allow-estimate" in res.stderr


def test_conflicting_model_values_are_refused_not_last_wins():
    res = run("calc", "--model", "qwen3-8b", "--model", "qwen3-4b")
    assert res.returncode == 2, res.stdout
    text = res.stdout + res.stderr
    assert "qwen3-8b" in text and "qwen3-4b" in text
    assert "Qwen3 4B" not in text  # no ledger was produced


def test_conflicting_quant_values_are_refused():
    res = run("calc", "--model", "qwen3-8b", "--quant", "q4_k_m", "--quant", "q8_0")
    assert res.returncode == 2
    text = res.stdout + res.stderr
    assert "q4_k_m" in text and "q8_0" in text


def test_conflicting_ctx_values_are_refused():
    res = run("calc", "--model", "qwen3-8b", "--ctx", "4096", "--ctx", "8192")
    assert res.returncode == 2
    assert "4096" in res.stderr and "8192" in res.stderr


def test_repeated_identical_value_is_not_an_error():
    """Deduplicating identical repeats must not break generated command lines."""
    res = run("calc", "--model", "qwen3-8b", "--model", "qwen3-8b", "--json")
    assert res.returncode == 0, res.stderr
    payload = json.loads(res.stdout)
    assert payload["model_id"] == "qwen3-8b"


def test_repeated_json_flag_is_not_an_error():
    """`--json` is legal at both levels, so a doubled flag must stay harmless."""
    res = run("--json", "calc", "--model", "qwen3-8b", "--json")
    assert res.returncode == 0, res.stderr
    json.loads(res.stdout)


def test_conflict_error_json_is_parseable():
    res = run("calc", "--model", "qwen3-8b", "--model", "qwen3-4b", "--json")
    assert res.returncode == 2
    payload = json.loads(res.stdout)
    assert payload["error"] == "conflicting_values"
    assert payload["details"]["option"] == "--model"
