#!/usr/bin/env python3
"""Quality gate for Qwen4 CPU decode options.

Runs a fixed prompt suite through llama-cli with a reference configuration
(no speculative decoding, exact target LM head) and candidate configurations,
then compares the generated text and (optionally) the top-2 logits margins.

The gate treats token-for-token equality as a hard pass for temp=0 tests; when
text differs it prints the first divergence and, with --margin, the top-2
logits at that position so near-tie flips (batched verify vs single-token
decode numerical paths) can be distinguished from real corruption.

Usage:
  python bench/quality_gate.py
  python bench/quality_gate.py --tokens 32 --max-prompts 4 --margin
  python bench/quality_gate.py --cli build/bin/llama-cli.exe --hot-rows C:/Users/cc/models/py65536.txt
"""
from __future__ import annotations

import argparse
import hashlib
import os
import re
import subprocess
import sys
from pathlib import Path

PROMPTS = [
    "Write a Python function to parse a JSON config file and return a dict. Include error handling.",
    "Write a C++ function to reverse a linked list.",
    "Explain in one paragraph how a hash table handles collisions.",
    "The capital of France is",
]

DEFAULT_MODEL = r"C:\Users\cc\models\Qwen4-35B-A3B-ik_llama-IQ4_KS.gguf"
DEFAULT_COMPANION = r"C:\Users\cc\models\Qwen4-35B-A3B-ik_llama-MTP-Q8_0.gguf"
DEFAULT_HOT = r"C:\Users\cc\models\py65536.txt"


def strip_logs(text: str, prompt: str) -> str:
    """Extract generated text from llama-cli output (stdout+stderr redirected together)."""
    # Generated text is emitted between the prompt echo / 'n_keep = 0' and the timing line.
    i = text.find("n_keep = 0")
    j = text.find("main: prompt eval")
    if i < 0 or j <= i:
        i = 0
        j = len(text)
    seg = text[i:j]
    seg = re.sub(r"\[SF1BIT\][^\n]*\n?", "", seg)
    seg = re.sub(r"delta-net replay[^\n]*\n?", "", seg)
    seg = re.sub(r"LLAMA_GRAPH_SLOTS:[^\n]*\n?", "", seg)
    seg = re.sub(r"draft head(?: dynamic)?:[^\n]*\n?", "", seg)
    seg = re.sub(r"llm_draft_dyn_get:[^\n]*\n?", "", seg)
    seg = re.sub(r"generate: n_ctx[^\n]*\n", "", seg)
    # Margin diagnostics can be interleaved on the same stdout line before the marker.
    seg = re.sub(r"\[margin\][^\n]*\n?", "", seg)
    # Remove prompt echo at the start (llama-cli prints the prompt verbatim).
    idx = seg.find(prompt)
    if idx >= 0:
        seg = seg[idx + len(prompt):]
    return seg.strip()


def parse_margins(text: str):
    out = []
    pat = re.compile(
        r"\[margin\]\s+(\w+)\s+idx=(-?\d+)\s+pick=(\d+)\s+top1=(\d+)\s+([-0-9.]+)\s+"
        r"top2=(-?\d+)\s+([-0-9.inf]+)\s+margin=([-0-9.inf]+)"
    )
    for m in pat.finditer(text):
        out.append({
            "tag": m.group(1),
            "idx": int(m.group(2)),
            "pick": int(m.group(3)),
            "top1": int(m.group(4)),
            "v1": float(m.group(5)),
            "top2": int(m.group(6)),
            "v2": float(m.group(7)),
            "margin": float(m.group(8)),
        })
    return out


def run_cli(cli: str, args: list[str], env: dict[str, str], timeout: int):
    res = subprocess.run([cli] + args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env, timeout=timeout)
    return res.returncode, res.stdout.decode("utf-8", errors="replace")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cli", default=str(Path(__file__).resolve().parent.parent / "build" / "bin" / "llama-cli.exe"))
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--companion", default=DEFAULT_COMPANION)
    ap.add_argument("--hot-rows", default=DEFAULT_HOT)
    ap.add_argument("--tokens", type=int, default=32)
    ap.add_argument("--max-prompts", type=int, default=len(PROMPTS))
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--margin", action="store_true", help="enable LLAMA_LOG_SAMPLE_MARGIN and print top-2 logits at first diff")
    ap.add_argument("--timeout", type=int, default=600)
    args = ap.parse_args()

    cli = args.cli
    if not Path(cli).exists():
        print(f"missing cli: {cli}", file=sys.stderr)
        return 2

    base_env = dict(os.environ)
    base_env["LLAMA_DN_REPLAY"] = "1"
    base_env.pop("LLAMA_MODCHIP_SF1BIT", None)
    base_env.pop("LLAMA_DRAFT_HEAD_ROWS", None)
    base_env.pop("LLAMA_DRAFT_HEAD_DYNAMIC", None)
    base_env.pop("LLAMA_DRAFT_HEAD_MAX", None)
    if args.margin:
        base_env["LLAMA_LOG_SAMPLE_MARGIN"] = "1"
    else:
        base_env.pop("LLAMA_LOG_SAMPLE_MARGIN", None)

    common = [
        "-m", args.model,
        "-c", "1024",
        "-t", str(args.threads), "-tb", str(args.threads),
        "--temp", str(args.temp), "-s", str(args.seed),
        "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0",
        "--no-warmup", "-dple", "--cpu-affinity", "--sf1bit-lmhead", "off",
    ]
    if args.temp > 0:
        common += ["--min-p", "0.05", "--top-k", "20"]

    hot_ok = bool(args.hot_rows) and Path(args.hot_rows).exists()
    configs = {
        "ref_nospec_exact": [],
        "mtp_n5_exact_target": ["-md", args.companion, "--spec-type", "mtp:n_max=5,p_min=0.0"],
        "mtp_n3_exact_target": ["-md", args.companion, "--spec-type", "mtp:n_max=3,p_min=0.0"],
    }
    if hot_ok:
        hot_env = dict(base_env)
        hot_env["LLAMA_DRAFT_HEAD_ROWS"] = args.hot_rows
        hot_env["LLAMA_DRAFT_HEAD_DYNAMIC"] = "1"
        hot_env["LLAMA_DRAFT_HEAD_MAX"] = "73728"
        configs["mtp_n5_hotq2k_exact_target"] = ["-md", args.companion, "--spec-type", "mtp:n_max=5,p_min=0.0", "-mtprot", "q2_K"]
    else:
        hot_env = None

    prompts = PROMPTS[: args.max_prompts]
    print(f"cli={cli}\ntokens={args.tokens} temp={args.temp} seed={args.seed} margin={args.margin}")
    failures = 0
    for pi, prompt in enumerate(prompts):
        print(f"\n=== prompt {pi}: {prompt[:70]}...")
        texts = {}
        outs = {}
        for name, extra in configs.items():
            env = hot_env if name.startswith("mtp_n5_hot") and hot_env is not None else base_env
            rc, out = run_cli(cli, common + ["-p", prompt, "-n", str(args.tokens)] + extra, env, args.timeout)
            txt = strip_logs(out, prompt)
            texts[name] = txt
            outs[name] = out
            h = hashlib.md5(txt.encode()).hexdigest()[:10]
            print(f"  {name:32s} rc={rc} len={len(txt):4d} md5={h}")
        ref = texts["ref_nospec_exact"]
        for name, txt in texts.items():
            if name == "ref_nospec_exact":
                continue
            if txt == ref:
                print(f"  PASS {name}: identical to reference")
                continue
            failures += 1
            k = next((i for i in range(min(len(ref), len(txt))) if ref[i] != txt[i]), min(len(ref), len(txt)))
            print(f"  DIFF {name}: first diff at {k}")
            print(f"    ref : {ref[max(0,k-50):k+100]!r}")
            print(f"    cand: {txt[max(0,k-50):k+100]!r}")
            if args.margin:
                ma = parse_margins(outs["ref_nospec_exact"])
                mb = parse_margins(outs[name])
                for i in range(min(len(ma), len(mb))):
                    if ma[i]["pick"] != mb[i]["pick"] or ma[i]["top1"] != mb[i]["top1"]:
                        print(f"    margin sample#{i} ref ={ma[i]}")
                        print(f"    margin sample#{i} cand={mb[i]}")
                        break
    print(f"\nRESULT: {'PASS' if failures == 0 else str(failures) + ' diff(s)'}")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
