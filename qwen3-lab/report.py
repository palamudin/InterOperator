#!/usr/bin/env python3
"""Summarize randomized, interleaved timings with paired ratios and intervals."""

from pathlib import Path
import csv
import argparse
import numpy as np


def load(path):
    data, blocks, info = {}, set(), None
    order, counts, cpu = {}, {}, {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            rd = int(r["round"])
            cur = tuple(r[k] for k in ("work", "threads", "prefix", "steps", "seed"))
            if r["work"] == "scale":
                if (
                    r["plan"] not in ("t" + r["threads"], "chain" + r["threads"])
                    or int(r["cpu_ns"]) <= 0
                ):
                    raise ValueError("invalid worker or CPU count")
                cpu.setdefault(r["plan"], []).append(int(r["cpu_ns"]) / int(r["steps"]) / 1e6)
                cur = (cur[0], "mixed", *cur[2:])
            if info is None:
                info = cur
            if cur != info or rd in data.get(r["plan"], {}):
                raise ValueError("inconsistent trial in " + str(path))
            order.setdefault(rd, []).append(int(r["order"]))
            if r["work"] == "greedy":
                values = tuple(int(r[k]) for k in ("passes", "lookups", "drafted", "accepted"))
                passes, lookups, drafted, accepted = values
                if (
                    counts.setdefault(r["plan"], values) != values
                    or not 0 <= accepted <= drafted
                    or not 0 <= lookups <= passes
                    or passes + accepted - int(r["steps"]) not in (0, 1)
                ):
                    raise ValueError("inconsistent generation statistics")
            ns = int(r["elapsed_ns"]) / int(r["steps"])
            if ns <= 0 or abs(ns - float(r["ns_per_step"])) > 0.001:
                raise ValueError("time column mismatch")
            data.setdefault(r["plan"], {})[rd] = ns / 1e6
            blocks.add(rd)
    if (
        not blocks
        or blocks != set(range(1, len(blocks) + 1))
        or any(set(t) != blocks for t in data.values())
    ):
        raise ValueError("incomplete file: " + str(path))
    if any(sorted(block) != list(range(len(data))) for block in order.values()):
        raise ValueError("invalid trial order")
    return info, {k: np.array([v[i] for i in sorted(blocks)]) for k, v in data.items()}, counts, cpu


def estimates(a, b):
    ratios = a / b
    g = np.random.default_rng(625371)
    samples = g.choice(ratios, (10000, len(a)), replace=True)
    lo, hi = np.percentile(np.median(samples, axis=1), [2.5, 97.5])
    return np.median(ratios), lo, hi, int((a > b).sum())


def report(path, base):
    info, data, counts, cpu = load(path)
    print(
        f"{path}  {info[0]}, {info[1]} thread(s), prefix {info[2]}, {info[3]} step(s), seed {info[4]}"
    )
    if base is None:
        base = next(
            (
                key
                for key in (
                    "serial",
                    "w1",
                    "t1",
                    "reload",
                    "a4" if info[0] == "decode" else "a0",
                    "p4",
                )
                if key in data
            ),
            sorted(data)[0],
        )
    if base not in data:
        raise ValueError(f"no baseline {base} in {path}")
    baseline = data[base]
    print(
        f"{'plan':15s} {'ms/step':>9s} {'steps/s':>9s} {'paired vs ' + base:>15s}    95% bootstrap       wins"
    )
    for key, b in sorted(data.items(), key=lambda item: np.median(item[1])):
        p, lo, hi, wins = estimates(baseline, b)
        extra = ""
        if key in cpu:
            extra = f"  {np.median(cpu[key]):.3f} CPU ms/step"
        if key in counts:
            passes, lookups, drafted, accepted = counts[key]
            extra = (
                f"  {passes} passes, {accepted}/{drafted} accepted"
                if drafted
                else f"  {passes} passes"
            )
        print(
            f"{key:15s} {np.median(b):9.3f} {1000 / np.median(b):9.2f} {p:14.3f}x   [{lo:.3f}, {hi:.3f}]   {wins:3d}/{len(b)}{extra}"
        )
    print()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base")
    p.add_argument("paths", nargs="+", type=Path)
    args = p.parse_args()
    for path in args.paths:
        report(path, args.base)
