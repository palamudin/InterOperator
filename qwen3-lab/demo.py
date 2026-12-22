"""Run one plain-text request using the local GGUF vocabulary and packed weights."""

import argparse
import codecs
import functools
from pathlib import Path
import subprocess
import sys
import tempfile

from pack import VOCAB, checked_source, skip, string, u

ROOT = Path(__file__).resolve().parent


def byte_alphabet():
    # The byte-level BPE vocabulary maps each of 256 byte values to a printable
    # Unicode character. The nonprinting bytes are assigned code points from 256.
    direct = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
    extra = iter(range(256, 512))
    return [chr(i if i in direct else next(extra)) for i in range(256)]


class Tokenizer:
    """Plain text and a single chat turn for the pinned Qwen3 GGUF only."""

    def __init__(self, gguf):
        arrays = {}
        with gguf.open("rb") as f:
            checked_source(f)
            f.seek(16)
            n = u(f, "Q")
            for _ in range(n):
                key, kind = string(f), u(f, "I")
                if key in ("tokenizer.ggml.tokens", "tokenizer.ggml.merges"):
                    if kind != 9 or u(f, "I") != 8:
                        raise ValueError("expected string array")
                    arrays[key] = [string(f) for _ in range(u(f, "Q"))]
                else:
                    skip(f, kind)
        self.vocab = arrays["tokenizer.ggml.tokens"]
        self.ids = {s: i for i, s in enumerate(self.vocab)}
        self.ranks = {tuple(s.split(" ")): i for i, s in enumerate(arrays["tokenizer.ggml.merges"])}
        self.symbols = byte_alphabet()
        self.inverse = {c: i for i, c in enumerate(self.symbols)}

    @functools.lru_cache(maxsize=4096)
    def segment(self, text):
        symbols = [self.symbols[b] for b in text.encode("utf-8")]
        while len(symbols) > 1:
            pairs = zip(symbols, symbols[1:])
            best = min((p for p in pairs if p in self.ranks), key=self.ranks.get, default=None)
            if best is None:
                break
            merged = []
            i = 0
            while i < len(symbols):
                if i + 1 < len(symbols) and (symbols[i], symbols[i + 1]) == best:
                    merged.append(symbols[i] + symbols[i + 1])
                    i += 2
                else:
                    merged.append(symbols[i])
                    i += 1
            symbols = merged
        return tuple(self.ids[s] for s in symbols)

    def encode(self, text):
        import regex

        # Qwen2 pre-tokenization, used by this Qwen3 release. Treat control-like
        # strings within the user's text as ordinary input.
        pattern = (
            r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}|"
            r" ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
        )
        return [i for span in regex.findall(pattern, text) for i in self.segment(span)]

    def chat(self, message):
        return (
            [self.ids["<|im_start|>"]]
            + self.encode("user\n" + message)
            + [self.ids["<|im_end|>"], self.ids["Ċ"], self.ids["<|im_start|>"]]
            + self.encode("assistant\n")
            + [self.ids["<think>"], self.ids["ĊĊ"], self.ids["</think>"], self.ids["ĊĊ"]]
        )

    def piece(self, token):
        if token < 0 or token >= VOCAB:
            raise ValueError("bad token")
        if token >= self.ids["<|endoftext|>"]:
            return b""
        return bytes(self.inverse[c] for c in self.vocab[token])


def self_test(tok):
    fixtures = ROOT / "fixtures"
    expected = [int(v) for v in (fixtures / "validation.ids").read_text().split()]
    actual = []
    for line in (fixtures / "prompts.txt").read_text(encoding="utf-8").splitlines():
        ids = tok.encode(line)
        if b"".join(tok.piece(i) for i in ids).decode("utf-8") != line:
            raise ValueError("round trip failed")
        if actual:
            actual.append(-1)
        actual += ids
    if actual != expected:
        raise ValueError("validation token IDs differ from llama-tokenize")
    for request in (fixtures / "requests.txt").read_text(encoding="utf-8").splitlines():
        name, message = request.split(" ", 1)
        ids = [int(i) for i in (fixtures / (name + ".ids")).read_text().split()]
        if tok.chat(message) != ids:
            raise ValueError("chat token IDs differ for " + name)
    print("All prompt and chat IDs match the stored llama-tokenize fixtures.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("gguf", type=Path)
    p.add_argument("packed", type=Path, nargs="?")
    p.add_argument("message", nargs="?")
    p.add_argument("--steps", type=int, default=48)
    p.add_argument("--prefill", type=int, choices=range(1, 9), default=8)
    p.add_argument(
        "--width",
        type=int,
        choices=range(1, 9),
        default=1,
        help="verify up to WIDTH-1 guesses on each pass",
    )
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    tok = Tokenizer(args.gguf)
    if args.check:
        self_test(tok)
        return
    if not args.packed or not args.message:
        p.error("supply a packed model and message or use --check")
    ids = tok.chat(args.message)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "prompt.ids"
        path.write_text(" ".join(map(str, ids)) + "\n")
        cmd = [
            ROOT / "speculate",
            args.packed,
            path,
            str(args.steps),
            "--generate",
            str(args.prefill),
            str(args.width),
        ]
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        with subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True) as proc:
            for line in proc.stdout:
                sys.stdout.write(decoder.decode(tok.piece(int(line))))
                sys.stdout.flush()
            print(decoder.decode(b"", final=True))
            if proc.wait():
                raise SystemExit("generation failed")


if __name__ == "__main__":
    main()
