#!/usr/bin/env python3
"""Compile one verified Qwen3-0.6B Q8_0 GGUF into the AVX2 panel layout."""

import argparse
import hashlib
import os
from pathlib import Path
import struct
from tempfile import NamedTemporaryFile

import numpy as np

SOURCE_SHA256 = "9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031"
MAGIC = b"INTEROP-Q3-Q8-v1"
D, H, FF, N, VOCAB = 1024, 128, 3072, 28, 151936
Q8 = np.dtype([("scale", "<u2"), ("q", "i1", 32)])


def u(f, kind):
    return struct.unpack("<" + kind, f.read(struct.calcsize("<" + kind)))[0]


def string(f):
    return f.read(u(f, "Q")).decode("utf-8")


def skip(f, typ):
    if typ == 8:
        f.seek(u(f, "Q"), 1)
    elif typ == 9:
        sub, n = u(f, "I"), u(f, "Q")
        for _ in range(n):
            skip(f, sub)
    else:
        f.seek((1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8)[typ], 1)


def directory(f):
    if f.read(4) != b"GGUF" or u(f, "I") != 3:
        raise ValueError("requires GGUF v3")
    nt, nk = u(f, "Q"), u(f, "Q")
    for _ in range(nk):
        string(f)
        skip(f, u(f, "I"))
    tensors = {}
    for _ in range(nt):
        name = string(f)
        dims = tuple(u(f, "Q") for _ in range(u(f, "I")))
        tensors[name] = (dims, u(f, "I"), u(f, "Q"))
    return (f.tell() + 31) // 32 * 32, tensors


def write_matrix(a, out):
    # Each 32x32 panel has one 64-byte scale line and 16 lines of codes.
    # Each successive 4-byte group in a load belongs to a different output.
    m, k = a.shape
    for i in range(0, m, 1024):
        panels = a[i : i + 1024].reshape(-1, 32, k).transpose(0, 2, 1)
        n = panels.shape[0] * k
        tile = np.empty((n, 1088), dtype=np.uint8)
        tile[:, :64] = panels["scale"].reshape(n, 32).view("u1")
        tile[:, 64:] = panels["q"].reshape(n, 32, 8, 4).transpose(0, 2, 1, 3).reshape(n, 1024)
        if (tile[:, 64:] == 128).any():
            raise ValueError("unsupported -128 code")
        out.write(tile.tobytes())


def checked_source(f):
    h = hashlib.sha256()
    for b in iter(lambda: f.read(4 * 1024 * 1024), b""):
        h.update(b)
    if h.hexdigest() != SOURCE_SHA256:
        raise ValueError("GGUF checksum mismatch. Expected " + SOURCE_SHA256)
    f.seek(0)


def pack(source, target):
    if source.resolve() == target.resolve():
        raise ValueError("use a separate output file")
    with source.open("rb") as f:
        checked_source(f)
        base, tensors = directory(f)
        target.parent.mkdir(exist_ok=True, parents=True)
        tmp = NamedTemporaryFile(dir=target.parent, delete=False)
        try:
            with tmp as out:
                out.write(MAGIC.ljust(64, b"\0"))

                def emit(name, k, rows=0):
                    dims, typ, off = tensors.pop(name + ".weight")
                    if dims != ((k, rows) if rows else (k,)) or typ != (8 if rows else 0):
                        raise ValueError("unexpected tensor " + name)
                    f.seek(base + off)
                    if rows:
                        # Limit working memory by packing the vocabulary in slices.
                        for r in range(0, rows, 1024):
                            nr = min(1024, rows - r)
                            a = np.fromfile(f, dtype=Q8, count=nr * k // 32).reshape(nr, k // 32)
                            write_matrix(a, out)
                    else:
                        out.write(f.read(k * 4))

                emit("output_norm", D)
                for i in range(N):
                    p = f"blk.{i}."
                    for key, k in [
                        ("attn_norm", D),
                        ("attn_q_norm", H),
                        ("attn_k_norm", H),
                        ("ffn_norm", D),
                    ]:
                        emit(p + key, k)
                for i in range(N):
                    p = f"blk.{i}."
                    for key, k, m in [
                        ("attn_q", D, 2 * D),
                        ("attn_k", D, D),
                        ("attn_v", D, D),
                        ("attn_output", 2 * D, D),
                        ("ffn_gate", D, FF),
                        ("ffn_up", D, FF),
                        ("ffn_down", FF, D),
                    ]:
                        emit(p + key, k, m)
                emit("token_embd", D, VOCAB)
                if tensors or out.tell() != 633495616:
                    raise ValueError("unexpected output layout")
                out.write(bytes(65536))  # lookahead padding
            os.replace(tmp.name, target)
        finally:
            Path(tmp.name).unlink(missing_ok=True)
    print("Packed", target, target.stat().st_size, "bytes")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("target", type=Path)
    args = p.parse_args()
    pack(args.source, args.target)
