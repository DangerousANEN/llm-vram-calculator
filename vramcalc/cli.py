# -*- coding: utf-8 -*-
"""Command line interface.

Human output is a transparent ledger with explicit units, sources and limits.
``--json`` emits the same facts for scripts and tests. Anything unsupported is
refused with a stable error code and a migration hint instead of a guessed
number.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

from . import __version__
from .errors import CalcError, InvalidParameter
from .catalog import corpus_facts, estimated_quants, get_model, list_models, published_quants
from .core import (
    GIB,
    KV_DTYPE_BYTES,
    compute_ledger,
    legacy_heuristic_estimate,
    refuse_legacy_params,
    refuse_offload,
)
from .bench import DEFAULT_PROMPT, run_bench

EPILOG = """\
units: every memory figure is GiB (1 GiB = 1024^3 bytes) and the exact byte value
       is printed too. Nothing here is a measured VRAM reading.

examples:
  python -m vramcalc models
  python -m vramcalc calc --model qwen2.5-7b-instruct --quant q4_k_m --ctx 8192
  python -m vramcalc calc --model qwen3-8b --quant bf16 --ctx 32768 --batch 4 --json

note: the `bench` subcommand is temporarily disabled in this release (no network
      probe is shipped); it refuses with a migration hint instead of measuring.
"""


def _gib(n: int) -> str:
    return f"{n / GIB:.3f} GiB"


#: Human wording for the machine ``weights.source`` codes. A report must not
#: print the internal token as its explanation, and fp16 must not be described
#: as a file: at the pinned revisions no separate FP16 file exists.
_WEIGHTS_SOURCE_TEXT = {
    "official_gguf": "exact byte sum of the official GGUF files at the pinned revision",
    "official_safetensors": "exact byte sum of the official bf16 safetensors shards at the pinned revision",
    "official_safetensors_size_equivalent": (
        "official bf16 safetensors shards, reported as an fp16 size equivalent "
        "(there is no separate FP16 file at this revision)"
    ),
    "estimated_bytes_per_param": "labelled estimate: bytes/parameter x a parameter count derived from the config",
}


def _weights_source_text(source: str) -> str:
    return _WEIGHTS_SOURCE_TEXT.get(str(source), str(source))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="vram-calc",
        description="Config-grounded memory ledger for dense LLM inference (weights + KV bytes).",
        epilog=EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--version", action="version", version=f"llm-vram-calculator {__version__}")
    p.add_argument("--json", action="store_true", help="machine readable output")
    sub = p.add_subparsers(dest="cmd")

    sub.add_parser("models", help="list revision-pinned supported models").add_argument(
        "--json", action="store_true", default=argparse.SUPPRESS, help="machine readable output"
    )

    c = sub.add_parser("calc", help="weights + KV cache ledger for one model")
    c.add_argument("--model", "-m", help="catalogue model id (see `models`)")
    c.add_argument("--quant", "-q", default="q4_k_m", help="weight quantisation (default: q4_k_m)")
    c.add_argument("--ctx", type=int, default=8192, help="allocated context in tokens (default: 8192)")
    c.add_argument("--batch", type=int, default=1, help="parallel sequences (default: 1)")
    c.add_argument(
        "--kv-dtype",
        default="fp16",
        choices=sorted(KV_DTYPE_BYTES),
        help="KV cache element type; only fp16/bf16 are modelled",
    )
    c.add_argument(
        "--overhead-gib",
        type=float,
        default=None,
        help="manual runtime-overhead bound in GiB (not estimated by the tool)",
    )
    c.add_argument(
        "--allow-estimate",
        action="store_true",
        help="allow a labelled bytes/parameter estimate when no official file exists for the quant",
    )
    # --- removed / refused legacy options -------------------------------------
    c.add_argument("--params", type=float, default=None, help="REMOVED: parameter-count heuristic mode")
    c.add_argument(
        "--legacy-heuristic",
        action="store_true",
        help="with --params: print a clearly labelled non-config-grounded rough estimate",
    )
    c.add_argument("--kv-quant", default=None, help="REMOVED: quantized KV cache is not modelled")
    c.add_argument("--mla", action="store_true", help="REMOVED: MLA geometry is not modelled")
    c.add_argument("--cpu-offload-gib", type=float, default=None, help="REMOVED: offload is not modelled")
    c.add_argument("--json", action="store_true", default=argparse.SUPPRESS, help="machine readable output")

    b = sub.add_parser(
        "bench",
        help="TEMPORARILY DISABLED: the streaming probe is not shipped in this release",
        description=(
            "TEMPORARILY DISABLED. The old streaming probe was removed after a release-safety review and "
            "this release ships no network-capable benchmark: `bench` refuses immediately with the code "
            "`benchmark_disabled` (exit 2) and a migration hint. A correct bounded local probe needs a "
            "redesign and is not part of this release."
        ),
    )
    b.add_argument("--url", default="http://127.0.0.1:8000/v1", help="OpenAI-compatible base URL")
    b.add_argument("--model", default="local-model", help="model name for the request")
    b.add_argument("--prompt", default=DEFAULT_PROMPT)
    b.add_argument("--tokens", type=int, default=120, help="max_tokens (1..8192)")
    b.add_argument("--api-key", default=None, help="bearer token (prefer the env var instead)")
    b.add_argument("--json", action="store_true", default=argparse.SUPPRESS, help="machine readable output")
    return p


#: Command-line options that take exactly one value, mapped to a canonical name.
#: Repeating one of these with a DIFFERENT value used to be resolved by argparse's
#: "last one wins" rule: `--model qwen3-8b --model qwen3-4b` exited 0 and answered
#: for qwen3-4b, so a copy-paste mistake produced a confident wrong ledger.
_VALUE_OPTIONS = {
    "--model": "--model",
    "-m": "--model",
    "--quant": "--quant",
    "-q": "--quant",
    "--ctx": "--ctx",
    "--batch": "--batch",
    "--kv-dtype": "--kv-dtype",
    "--overhead-gib": "--overhead-gib",
    "--params": "--params",
    "--kv-quant": "--kv-quant",
    "--cpu-offload-gib": "--cpu-offload-gib",
    "--url": "--url",
    "--prompt": "--prompt",
    "--tokens": "--tokens",
    "--api-key": "--api-key",
}


def _repeated_value_conflicts(raw):
    """Return ``(option, first, second)`` for a contradicted option, else None.

    Identical repeats stay legal: shell-generated command lines often repeat a
    value, and ``--json`` is valid at both levels of the parser.
    """
    seen = {}
    i = 0
    while i < len(raw):
        token = raw[i]
        if token == "--":
            break
        canonical = _VALUE_OPTIONS.get(token.split("=", 1)[0])
        if canonical is None:
            i += 1
            continue
        if "=" in token:
            value = token.split("=", 1)[1]
            i += 1
        elif i + 1 < len(raw):
            value = raw[i + 1]
            i += 2
        else:
            i += 1
            continue
        if canonical in seen and seen[canonical] != value:
            return canonical, seen[canonical], value
        seen.setdefault(canonical, value)
    return None


def _print_models(as_json: bool) -> int:
    if as_json:
        print(json.dumps({"models": list_models(), "catalog": corpus_facts()}, indent=2, ensure_ascii=False))
        return 0
    cat = corpus_facts()
    print("Supported revision-pinned dense models")
    print(f"catalogue: {cat['data_source']} (generated {cat['generated_at']})")
    for m in list_models():
        src = m["source"]
        cfg = m["config"]
        print()
        print(f"  {m['id']}  -  {m['display_name']}  [{m['license']}]")
        print(f"    repo      : {src['repo']} @ {src['revision']}")
        print(f"    config    : sha256 {src['config_sha256'][:16]}...")
        print(
            f"    geometry  : {cfg['num_hidden_layers']} layers, {cfg['num_attention_heads']} heads, "
            f"{cfg['num_key_value_heads']} KV heads"
        )
        qs = []
        size_equivalents = []
        for q in published_quants(m):
            entry = m["weights"][q]
            # fp16 is not a file at these revisions: the official shards are
            # bfloat16, so the "fp16" total is the same bytes under another name.
            if entry.get("source") == "official_safetensors_size_equivalent":
                size_equivalents.append(f"{q} ({entry['bytes']} B)")
            else:
                qs.append(f"{q} ({entry['bytes']} B)")
        print(f"    exact official files: {', '.join(qs)}")
        if size_equivalents:
            print(
                f"    size equivalent     : {', '.join(size_equivalents)}"
                " - no separate file of this type exists; the official bf16 shards are the same 2 bytes/element"
            )
        est = estimated_quants(m)
        if est:
            print(f"    estimated only      : {', '.join(est)} (requires --allow-estimate, labelled as approximate)")
    print()
    print("Unsupported families (MoE, MLA, sliding window, hybrid attention) are refused, never approximated.")
    return 0


def _print_ledger(d: dict) -> None:
    geom = d["geometry"]
    print()
    print("=" * 68)
    print(f" Memory ledger: {d['display_name']}  [{d['quant']}]")
    print("=" * 68)
    print(f" source            : {d['source']['repo']} @ {d['source']['revision']}")
    print(f" config sha256     : {d['source']['config_sha256']}")
    print(f" license           : {d['source']['license']}")
    print("-" * 68)
    print(
        f" geometry          : {geom['num_hidden_layers']} layers x {geom['num_key_value_heads']} KV heads "
        f"x {geom['head_dim']} head_dim  (head_dim from {geom['head_dim_source']})"
    )
    print(
        f" context           : {d['context']} tokens x {d['batch']} sequence(s), KV dtype {d['kv_dtype']} "
        f"({KV_DTYPE_BYTES[d['kv_dtype']]} bytes/element)"
    )
    print("-" * 68)
    print(f" weights           : {_gib(d['weights']['bytes']):>12}  ({d['weights']['bytes']} bytes)")
    print(f"   source          : {_weights_source_text(d['weights']['source'])}")
    # For the two official-file sources the detail line repeats the source line
    # word for word; only the size-equivalent and estimate codes add information.
    if d["weights"]["source"] not in ("official_gguf", "official_safetensors"):
        print(f"   {d['weights']['detail']}")
    if d["weights"]["size_equivalent"]:
        print("   !! SIZE EQUIVALENT, not a separate FP16 file at this revision")
    if d["weights"]["estimated"]:
        print("   !! ESTIMATE, not an official file size")
    print(f" KV cache          : {_gib(d['kv_cache']['bytes']):>12}"
          f"  ({d['kv_cache']['bytes']} bytes, {d['kv_cache']['bytes_per_token']} B/token/sequence)")
    print(f" subtotal          : {_gib(d['subtotal']['bytes']):>12}  (weights + KV)")
    overhead = d["runtime_overhead"]
    if overhead["bytes"] is None:
        print(f" runtime overhead  : {'unknown':>12}  ({overhead['kind']})")
    else:
        print(f" runtime overhead  : {_gib(overhead['bytes']):>12}  ({overhead['kind']})")
    if overhead["label"]:
        print(f"   {overhead['label']}")
    print(f" LEDGER TOTAL      : {_gib(d['ledger_total']['bytes']):>12}  (arithmetic sum, NOT measured VRAM)")
    print("-" * 68)
    print(" limits:")
    for item in d["limits"]:
        print(f"   - {item}")
    print()
    print(" " + d["verification"]["statement"])
    print("=" * 68)
    print()


def _refuse_conflicting_model_and_params(args) -> None:
    """``--params`` and ``--model`` name the model in two incompatible ways.

    The legacy heuristic derives layers and KV heads from a parameter count; a
    catalogue id derives them from a pinned config. A run that passed both used
    to exit 0 and silently ignore ``--model`` - the printed estimate never
    mentioned the model and even an unknown id was accepted. Refuse instead:
    an explicit argument must never be dropped, so the user has to say which
    question they are asking.
    """
    if args.legacy_heuristic and args.params is None:
        # The mode is selected by TWO flags: --legacy-heuristic only labels the
        # answer, --params supplies the input. Without --params the label had no
        # effect: `--legacy-heuristic --model qwen3-8b` printed a config-grounded
        # ledger and never mentioned the flag, and the bare flag answered
        # "missing_model", blaming the model instead of the missing --params.
        ledger_hint = (
            f"`python -m vramcalc calc --model {args.model} --quant {args.quant} --ctx {args.ctx}`"
            if args.model
            else "`python -m vramcalc calc --model <id> --quant q4_k_m --ctx 8192`"
        )
        raise InvalidParameter(
            "--legacy-heuristic selects the old parameter-count heuristic, but that mode is driven by "
            "--params <billions>; without --params the flag has no effect"
            + (f" and your --model {args.model} would be answered by the config-grounded ledger instead"
               if args.model else "")
            + f". Either add the input: `python -m vramcalc calc --legacy-heuristic --params 7 "
              f"--quant {args.quant} --ctx {args.ctx}` (labelled rough estimate), or drop --legacy-heuristic "
              f"and ask for a ledger: {ledger_hint}.",
            code="legacy_heuristic_requires_params",
            details={
                "flag": "--legacy-heuristic",
                "required": "--params",
                "model": args.model,
                "legacy_command": (
                    f"python -m vramcalc calc --legacy-heuristic --params 7 --quant {args.quant} --ctx {args.ctx}"
                ),
                "ledger_command": ledger_hint.strip("`"),
            },
        )
    if args.params is None or not args.legacy_heuristic:
        return
    if args.model:
        raise InvalidParameter(
            f"--params {args.params} and --model {args.model} ask for two different things: "
            "--params runs the old parameter-count heuristic (layers and KV heads guessed, NOT "
            "config-grounded), while --model reads the pinned config of a catalogue model. "
            f"Pick one: `python -m vramcalc calc --model {args.model} --quant {args.quant} "
            f"--ctx {args.ctx}` for a real ledger, or `python -m vramcalc calc --params {args.params} "
            f"--legacy-heuristic --quant {args.quant} --ctx {args.ctx}` for the labelled rough "
            "estimate. Neither flag is dropped silently.",
            code="conflicting_model_and_params",
            details={
                "model": args.model,
                "params_b": args.params,
                "model_command": (
                    f"python -m vramcalc calc --model {args.model} --quant {args.quant} --ctx {args.ctx}"
                ),
                "params_command": (
                    f"python -m vramcalc calc --params {args.params} --legacy-heuristic "
                    f"--quant {args.quant} --ctx {args.ctx}"
                ),
            },
        )
    if args.allow_estimate:
        raise InvalidParameter(
            "--allow-estimate has no effect with --legacy-heuristic: the legacy mode always multiplies "
            "the parameter count by a fixed bytes/parameter table entry and never consults an official "
            "file listing, so there is nothing to allow or refuse. Drop --allow-estimate, or use "
            "--model for a ledger where a labelled estimate is meaningful.",
            code="irrelevant_flag_for_legacy_mode",
            details={"flag": "--allow-estimate", "mode": "legacy_heuristic"},
        )


def _refuse_removed_flags(args) -> None:
    """Removed flags are refused before anything else, so they can never slip
    through the legacy migration path and look supported."""
    if args.cpu_offload_gib is not None:
        refuse_offload(args.cpu_offload_gib)
    if args.mla:
        from .errors import UnsupportedArchitecture

        raise UnsupportedArchitecture(
            "--mla: Multi-head Latent Attention has its own compressed cache geometry; this release does "
            "not model it and refuses instead of guessing.",
            code="mla_not_supported",
        )
    if args.kv_quant:
        from .errors import UnsupportedFeature

        raise UnsupportedFeature(
            f"--kv-quant {args.kv_quant}: only fp16/bf16 KV cache is modelled. Quantized KV cache sizes are "
            "runtime/block dependent and are refused instead of approximated. Use --kv-dtype fp16|bf16.",
            code="unsupported_kv_dtype",
        )


def _cmd_calc(args) -> int:
    _refuse_removed_flags(args)
    _refuse_conflicting_model_and_params(args)
    if args.params is not None and not args.legacy_heuristic:
        refuse_legacy_params(args.params)
    if args.params is not None and args.legacy_heuristic:
        est = legacy_heuristic_estimate(
            args.params,
            args.quant,
            args.ctx,
            args.batch,
            kv_dtype=args.kv_dtype,
            manual_overhead_gib=args.overhead_gib,
        )
        if args.json:
            print(json.dumps(est, indent=2, ensure_ascii=False))
            return 0
        print()
        print("=" * 68)
        print(" LEGACY HEURISTIC ESTIMATE - NOT CONFIG-GROUNDED")
        print("=" * 68)
        print(" This deliberately reproduces the old parameter-count heuristic so existing")
        print(" scripts can be migrated. Layer count and KV heads are GUESSED, not read from")
        print(" any model config, so this is not a ledger and must not be quoted as exact.")
        print("-" * 68)
        for k in est["assumptions"]:
            print(f"   - {k}")
        print("-" * 68)
        print(f" KV dtype          : {est['kv_dtype']} ({est['kv_bytes_per_element']} bytes/element)")
        print(f" context           : {est['context']} tokens x {est['batch']} sequence(s)")
        print(f" estimated weights : {est['weights_gib']:.3f} GiB ({est['weights_bytes']} bytes)")
        print(f" estimated KV      : {est['kv_gib']:.3f} GiB ({est['kv_bytes']} bytes)")
        if est["manual_overhead_gib"] is None:
            print(f" heuristic total   : {est['total_gib']:.3f} GiB (no overhead estimate included)")
        else:
            print(f" heuristic total   : {est['total_gib']:.3f} GiB (weights + KV only)")
            print(
                f" manual overhead   : {est['manual_overhead_gib']:.3f} GiB "
                f"({est['manual_overhead_bytes']} bytes, bound provided by the user, not estimated)"
            )
            print(
                f" total + bound     : {est['total_with_overhead_gib']:.3f} GiB "
                "(arithmetic sum; still not a ledger total)"
            )
        print("=" * 68)
        print(f" migrate: python -m vramcalc calc --model <id> --quant {args.quant} --ctx {args.ctx}")
        print()
        return 0
    if not args.model:
        raise CalcError(
            "calc needs --model. Run `python -m vramcalc models` for the supported list.",
            code="missing_model",
        )

    model = get_model(args.model)
    ledger = compute_ledger(
        model,
        quant=args.quant,
        context=args.ctx,
        batch=args.batch,
        kv_dtype=args.kv_dtype,
        manual_overhead_gib=args.overhead_gib,
        allow_estimate=args.allow_estimate,
    )
    data = ledger.to_dict()
    if args.json:
        print(json.dumps(data, indent=2, ensure_ascii=False))
    else:
        _print_ledger(data)
    return 0


def _cmd_bench(args) -> int:
    # The probe is disabled in this release: run_bench always raises
    # BenchmarkError(code="benchmark_disabled"), which main() turns into exit 2.
    # The legacy flags are still accepted so old invocations fail with a
    # migration hint instead of an "unrecognised argument" error.
    run_bench(args.url, args.model, args.prompt, args.tokens, api_key=args.api_key)
    return 0  # pragma: no cover - unreachable while the probe is disabled


def _silence_closed_stdout() -> None:
    """Point stdout at /dev/null after the reader closed the pipe.

    Once a reader such as ``| head`` exits, every further write raises
    ``BrokenPipeError`` - and even a handled one is retried by the interpreter's
    final flush, which prints "Exception ignored on flushing sys.stdout". Taking
    the descriptor out of the way makes both the pending flush and any later
    write harmless. This is not an error path: a truncated answer means the
    reader stopped early, so the exit code stays 0.
    """
    try:
        devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull, sys.stdout.fileno())
    except (OSError, ValueError, AttributeError):  # pragma: no cover - best effort
        pass


def main(argv=None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    # convenience: allow `vram-calc --model X --ctx 8192` without the subcommand.
    # `--json` is valid at both levels, so a leading `--json` followed by calc
    # options must also be routed to `calc`: otherwise argparse treats the next
    # token as a subcommand and reports "invalid choice: 'qwen3-8b'".
    if raw and raw[0].startswith("-"):
        if raw[0] == "--json":
            if len(raw) > 1 and raw[1].startswith("-") and raw[1] not in (
                "--json", "--version", "-h", "--help"
            ):
                raw = ["calc"] + raw
        elif raw[0] not in ("--version", "-h", "--help"):
            raw = ["calc"] + raw
    parser = build_parser()
    args = parser.parse_args(raw)
    as_json = bool(getattr(args, "json", False))
    conflict = _repeated_value_conflicts(raw)
    if conflict is not None:
        option, first, second = conflict
        try:
            raise InvalidParameter(
                f"{option} was given two different values: {first!r} and {second!r}. "
                "The last one used to win silently, so a copy-paste mistake produced a ledger for "
                "a model/parameter the user never chose. Keep exactly one value and re-run.",
                code="conflicting_values",
                details={"option": option, "values": [first, second]},
            )
        except CalcError as exc:
            if as_json:
                print(json.dumps(exc.to_dict(), indent=2, ensure_ascii=False))
            else:
                print(f"error [{exc.code}]: {exc.message}", file=sys.stderr)
            return exc.exit_code
    try:
        code = 0
        if args.cmd == "models":
            code = _print_models(as_json)
        elif args.cmd == "bench":
            code = _cmd_bench(args)
        elif args.cmd == "calc":
            code = _cmd_calc(args)
        else:
            parser.print_help()
        sys.stdout.flush()
        return code
    except BrokenPipeError:
        # the reader (`| head`, a short-lived parent) closed the pipe: the answer
        # was cut short by the caller, not by us. Silence the retried flush and
        # exit 0 so a pipeline step is not reported as a failed command.
        _silence_closed_stdout()
        return 0
    except CalcError as exc:
        if as_json:
            print(json.dumps(exc.to_dict(), indent=2, ensure_ascii=False))
        else:
            print(f"error [{exc.code}]: {exc.message}", file=sys.stderr)
        return exc.exit_code


if __name__ == "__main__":
    raise SystemExit(main())