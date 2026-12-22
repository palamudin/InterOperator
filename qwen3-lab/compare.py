"""Compare complete, teacher-forced Qwen3 logit vectors with a separate decoder."""

import argparse
import csv
import numpy as np


def compare(ids_path, source, candidate, out):
    ids = [int(t) for t in ids_path.read().split()]
    n = sum(t != -1 for t in ids)
    ref = np.memmap(source, mode="r", dtype="<f4")
    test = np.memmap(candidate, mode="r", dtype="<f4")
    if len(ref) != n * 151936 or len(test) != len(ref):
        raise ValueError("wrong logit dump size")
    rows = csv.writer(out, lineterminator="\n")
    rows.writerow(
        [
            "sequence",
            "position",
            "input",
            "reference_top1",
            "test_top1",
            "cosine",
            "rmse",
            "max_abs",
        ]
    )
    i, seq, pos = 0, 0, 0
    scores = []
    for t in ids:
        if t == -1:
            seq += 1
            pos = 0
            continue
        a = ref[i * 151936 : (i + 1) * 151936].astype(np.float64)
        b = test[i * 151936 : (i + 1) * 151936].astype(np.float64)
        if not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError("non-finite logit")
        diff = a - b
        cos = (a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum())
        top_a, top_b = a.argmax(), b.argmax()
        rows.writerow(
            [
                seq,
                pos,
                t,
                top_a,
                top_b,
                f"{cos:.10f}",
                f"{np.sqrt((diff * diff).mean()):.7f}",
                f"{np.abs(diff).max():.7f}",
            ]
        )
        scores.append((top_a == top_b, cos))
        pos += 1
        i += 1
    print(
        "Top-1 %d/%d. Mean cosine %.8f. Min cosine %.8f."
        % (
            sum(x for x, _ in scores),
            len(scores),
            np.mean([x for _, x in scores]),
            min(x for _, x in scores),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("ids", type=argparse.FileType("r"))
    p.add_argument("reference")
    p.add_argument("candidate")
    p.add_argument("csv", type=argparse.FileType("w"))
    args = p.parse_args()
    compare(args.ids, args.reference, args.candidate, args.csv)
