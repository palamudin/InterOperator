"""Reproduce a recorded workload. Run inside qwen3-lab. No downloads or model loading for --list."""

import argparse
import os
from pathlib import Path
import shlex
import subprocess
import sys

# The model path is always inserted after the executable. Preserve the initial
# variant order because the random permutation is relative to it.
RUNS = {
    "explore-ffn": "run ffn 1 19 2 8 318 plain p1 p2 p4 p8 p16 p32",
    "explore-ffn-3": "run ffn 3 15 2 8 1360 plain p1 p2 p4 p8 p16 p32",
    "cross-ffn": "run ffn 1 47 2 8 960 plain p4 carry4 early4x128 p16 carry16",
    "cross-decode": "run decode 1 19 4 12 961 plain p4 carry4 all4",
    "stripe-explore": "run ffn 1 23 1 8 2147 p4 carry4 s32 s32p s32x s128 s128p s128x s512 s512p s512x",
    "stripe-control": "run ffn 1 61 2 8 47142 p4 s3072p s512p s512x s128p s128x s32p s32x",
    "stripe-decode": "run decode 1 43 5 16 1142 plain p4 carry4 s3072p s512p s512x",
    "asm-sweep": "run ffn 1 41 2 9 59132 plain p4 a0 a1 a2 a4 a8 a16 a4t1 a4nta a4scale a4x",
    "asm-decode": "run decode 1 33 4 16 5097 plain p4 a0 a4 a4x a4all",
    **{f"known-{n}": f"reuse {n} 13 16 {751 + n} serial matrix tile once panel" for n in (2, 4, 8)},
    **{
        f"confirm-known-{n}": f"reuse {n} 21 96 {3011 + n} serial single tile panel"
        for n in (2, 4, 8)
    },
    **{
        f"greedy-{name}": f"speculate fixtures/{name}.ids 48 11 {seed} 1 4 8"
        for seed, name in enumerate(("repeat", "code", "prose", "rows", "edit"), 3813)
    },
    **{f"pair-{n}": f"reuse {n} 17 32 {4215 + n} panel reload share nohint" for n in (2, 4, 8)},
    **{f"confirm-pair-{n}": f"reuse {n} 33 128 {5213 + n} panel reload share" for n in (2, 4, 8)},
    **{f"scale-{n}": f"scale {n} 27 4 48 {7861 + n}" for n in (2, 3, 4)},
    **{f"spin-{n}": f"scale {n} 27 4 48 {8163 + n}" for n in (2, 3, 4)},
    **{f"chain-{n}": f"scale {n} 23 4 48 {8567 + n} chain" for n in (2, 3, 4)},
    "spin-chain-2": "scale 2 33 4 48 9063 chain",
    "stream": "pipeline-ref fixtures/code.ids 21 8642 12",
    "prefill": "pipeline-ref fixtures/edit.ids 13 7655 0",
    "stream-repeat": "pipeline-ref fixtures/prose.ids 25 9127 16",
}


def command(spec, model, rounds=None):
    program, *args = spec.split()
    if rounds is not None:
        at = {"run": 2, "reuse": 1, "scale": 1, "speculate": 2, "pipeline-ref": 1}[program]
        args[at] = str(rounds)
    return ["./" + program, model, *args]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--list", action="store_true", help="show all workload names and arguments")
    p.add_argument("--cpu", help="optional taskset CPU list, e.g. 2 or 0,2,4")
    p.add_argument("--model", default="model.io8")
    p.add_argument("--gguf", default="model.gguf")
    p.add_argument("--ref", type=Path, help="llama.cpp library directory for pipeline-ref")
    p.add_argument("--rounds", type=int, help="override the timed round count for a quick check")
    p.add_argument("workload", nargs="?", choices=RUNS)
    args = p.parse_args()
    if args.list:
        for name, spec in RUNS.items():
            cmd = command(spec, args.model, args.rounds)
            if spec.startswith("pipeline-ref"):
                cmd += [str(args.ref or "ref"), args.gguf]
            print(f"{name:20s}  {shlex.join(cmd)}")
        return
    if not args.workload:
        p.error("provide a workload or use --list")
    cmd = command(RUNS[args.workload], args.model, args.rounds)
    env = os.environ.copy()
    if cmd[0] == "./scale":
        env.setdefault("OMP_PROC_BIND", "close")
        env.setdefault("OMP_PLACES", "cores")
        env.setdefault("OMP_WAIT_POLICY", "PASSIVE")
        env["GOMP_SPINCOUNT"] = "10000" if args.workload.startswith("spin-") else "0"
    if cmd[0] == "./pipeline-ref":
        if not args.ref:
            p.error("supply --ref for the llama.cpp comparison")
        ref = str(args.ref.resolve())
        cmd.extend((ref, args.gguf))
        env["LD_LIBRARY_PATH"] = os.pathsep.join(
            [ref] + ([env["LD_LIBRARY_PATH"]] if env.get("LD_LIBRARY_PATH") else [])
        )
    if args.cpu:
        cmd = ["taskset", "-c", args.cpu, *cmd]
    print(shlex.join(cmd), file=sys.stderr)
    raise SystemExit(subprocess.call(cmd, env=env))


if __name__ == "__main__":
    main()
