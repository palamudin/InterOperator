"""Check the stored results and optionally re-run exact equivalence checks."""

import argparse
import csv
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile

from replay import RUNS
from report import load

PACKED_SHA256 = "ceea6c013176a5b3d60fb49abed85fa7fbb630a61245d321e8076c4a9bcedcb3"


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def recorded():
    files = {p.stem for p in Path("results").glob("*.csv")}
    if files != set(RUNS) | {"validation"}:
        raise ValueError("timings do not match the workload manifest")
    trials = 0
    for name, spec in RUNS.items():
        info, data, counts, _ = load(Path("results") / (name + ".csv"))
        work, threads, prefix, steps, seed = info
        tool, *args = spec.split()
        if tool == "run":
            kind, nt, rounds, count, pre, rng, *plans = args
        elif tool == "reuse":
            count, rounds, pre, rng, *plans = args
            kind, nt = "known", "1"
        elif tool == "scale":
            team, rounds, count, pre, rng, *feature = args
            kind, nt, plans = "scale", "mixed", ["t1", "t" + team]
            if feature == ["chain"]:
                plans.append("chain" + team)
        elif tool == "speculate":
            fixture, limit, rounds, rng, *widths = args
            plans = ["w" + w for w in widths]
            kind, nt, pre = "greedy", "1", str(len(Path(fixture).read_text().split()))
            count = str(len(Path("results", name + ".ids").read_text().split()))
            if int(count) > int(limit) or counts["w1"] != (int(count), 0, 0, 0):
                raise ValueError("invalid generated length in " + name)
        elif tool == "pipeline-ref":
            fixture, rounds, rng, count = args
            size = str(len(Path(fixture).read_text().split()))
            nt = "1"
            if count == "0":
                kind, pre, count, plans = (
                    "prefill",
                    "0",
                    size,
                    ["serial", "group4", "group8", "llama"],
                )
            else:
                kind, pre, plans = "stream", size, ["serial", "llama"]
        else:
            raise ValueError("unknown executable " + tool)
        if (
            (work, threads, prefix, steps, seed) != (kind, nt, pre, count, rng)
            or set(plans) != set(data)
            or any(len(a) != int(rounds) for a in data.values())
        ):
            raise ValueError("CSV disagrees with replay.py for " + name)
        trials += sum(len(a) for a in data.values())
    with open("results/validation.csv") as f:
        rows = list(csv.DictReader(f))
    ids = [t for t in Path("fixtures/validation.ids").read_text().split() if t != "-1"]
    if [r["input"] for r in rows] != ids or len(rows) != 199:
        raise ValueError("invalid validation sequence")
    top = sum(r["reference_top1"] == r["test_top1"] for r in rows)
    cosine = sum(float(r["cosine"]) for r in rows) / len(rows)
    if top != 197 or abs(cosine - 0.99969522) > 1e-8:
        raise ValueError("unexpected validation summary")
    print(
        f"{len(RUNS)} workloads, {trials} timed trials. Reference agreement {top}/{len(rows)}, mean cosine {cosine:.8f}."
    )


def model_check(model):
    if sha256(model) != PACKED_SHA256:
        raise ValueError("wrong packed model")
    with tempfile.TemporaryDirectory() as tmp:
        scores = Path(tmp) / "scores.f32"
        baseline = None
        for plan in ("plain", "a4all", "s512x"):
            subprocess.run(
                ["./run", model, "dump", "1", plan, "fixtures/validation.ids", scores],
                stdout=subprocess.DEVNULL,
                check=True,
            )
            digest = sha256(scores)
            if baseline is not None and digest != baseline:
                raise ValueError("score vectors changed in " + plan)
            baseline = digest
            print(plan, digest, flush=True)
    # Verify schedules after overwriting all uncommitted KV entries with NaNs.
    # The one-round timings below are smoke tests, not performance estimates.
    for task in (
        ["./reuse", model, "6", "1", "3", "1", "panel", "reload", "share", "nohint"],
        ["./scale", model, "3", "1", "2", "33", "2", "chain"],
        ["./pipeline", model, "fixtures/repeat.ids", "1", "3", "0"],
        ["./speculate", model, "fixtures/rows.ids", "16", "1", "4", "1", "4", "8"],
    ):
        subprocess.run(
            task,
            check=True,
            stdout=subprocess.DEVNULL,
            env={**os.environ, "OMP_WAIT_POLICY": "PASSIVE"},
        )
    for name in RUNS:
        if not name.startswith("greedy-"):
            continue
        fixture = Path("fixtures") / (name[7:] + ".ids")
        expected = Path("results", name + ".ids").read_text().split()
        for width in (1, 4, 8):
            cmd = ["./speculate", model, fixture, "48", "--generate", "8", str(width)]
            ids = subprocess.check_output(cmd, text=True).split()
            if ids != expected:
                raise ValueError(f"output changed for {name} at width {width}")
        print(name, len(expected), "matching output IDs for widths 1, 4, 8", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--model", type=Path, help="also check a packed model and the generation fixtures"
    )
    args = p.parse_args()
    recorded()
    if args.model:
        model_check(args.model)
