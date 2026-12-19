"""Create independent tokenizer fixtures on the export host. No Python ML packages on the Pi."""
import argparse
import hashlib
import json
from pathlib import Path
import re

from tokenizers import Tokenizer


def generate(source, output):
    token = Tokenizer.from_file(str(source / "tokenizer.json"))
    cfg = json.loads((source / "config.json").read_bytes())
    qwen = cfg["model_type"] == "qwen3"
    if (cfg["bos_token_id"], cfg["eos_token_id"]) != ((151643, 151645) if qwen else (1, 2)):
        raise ValueError("Expected a supported ChatML model")
    root = Path(__file__).resolve().parents[2]
    cpp = next((root / src / "main.cpp") for src in ("src", "native") if (root / src / "main.cpp").exists())
    code = cpp.read_text(encoding="utf8")
    system = code.split('system_text = "')[1].split('"')[0]
    prompts = re.findall('"([^"]+)"', code.split('prompts = {')[1].split('};')[0])
    if len(prompts) != 8:
        raise ValueError("Expected eight prompts")

    def ids(text):
        return token.encode(text, add_special_tokens=False).ids

    def chat(prompt):
        text = (f"<|im_start|>system\n{system}<|im_end|>\n"
                f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n")
        return text + ("<think>\n\n</think>\n\n" if qwen else "")

    cases = ["!", " A 3.14159, 0123!", "I'm here. WE'RE not. We'll try.", "a\t b!\r\n\n  end  ",
             "100%   ...\n\nA_b: 'Test'?!", "punctuation: #hello;foo--word!!\n", "TWO  12\n\n3", "cafe\u0301",
             "Gr\u00fc\u00dfe! \u65e5\u672c\u8a9e \U0001f30d", "e\u0301 \u1112\u1161\u11ab \u00e9",
             "\u0627\u0644\u0639\u0631\u0628\u064a\u0629 \u0915\u094d\u0937", "x\u0301\u0327!99", chat("Hi!")]
    if qwen:
        cases.extend(["<think>\n\n</think>\n\n", "<|im_start|>assistant\n!", "It's 2026! 'LL 7"])
    checksums = {}
    for name in ("tinyllm.bin", "reference.bin"):
        with (output / name).open("rb") as f:
            checksums[name] = hashlib.file_digest(f, "sha256").hexdigest()
    payload = dict(model=source.name, prompts=prompts, inputs=[ids(chat(p)) for p in prompts],
                   tokens={case: ids(case) for case in cases}, sha256=checksums)
    (output / "fixtures.json").write_text(json.dumps(payload, indent=2), encoding="ascii")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    options = parser.parse_args()
    generate(options.source, options.output)
