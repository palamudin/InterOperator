"""Regenerate the text fixtures using the tokenizer in the GGUF."""

import json
from pathlib import Path
import subprocess
import sys

root = Path(__file__).parent
exe, gguf = sys.argv[1:]
lines = []
for p in (root / "prompts.txt").read_text(encoding="utf-8").splitlines():
    data = subprocess.check_output([exe, "-m", gguf, "--no-bos", "--ids", "-p", p], text=True)
    lines.append(" ".join(map(str, json.loads(data))))
(root / "validation.ids").write_text("\n-1\n".join(lines) + "\n")
for request in (root / "requests.txt").read_text(encoding="utf-8").splitlines():
    name, message = request.split(" ", 1)
    prompt = (
        "<|im_start|>user\n" + message + "<|im_end|>\n<|im_start|>assistant\n"
        "<think>\n\n</think>\n\n"
    )
    data = subprocess.check_output([exe, "-m", gguf, "--no-bos", "--ids", "-p", prompt], text=True)
    (root / (name + ".ids")).write_text(" ".join(map(str, json.loads(data))) + "\n")
