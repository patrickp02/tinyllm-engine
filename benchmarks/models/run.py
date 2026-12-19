"""Pi 5 paired comparison. Requires Python 3.11+, no third-party Python packages."""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import shutil
import statistics
import subprocess
import time


ROOT = Path(__file__).resolve().parents[2]
CHAT = ROOT / "tinyllm-chat"


def verify(folder, check):
    data = json.loads((folder / "fixtures.json").read_bytes())
    for name in ("tinyllm.bin", "reference.bin"):
        with (folder / name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != data["sha256"][name]:
                raise ValueError(f"Wrong or incomplete {name}")
    if check:
        subprocess.run([CHAT, "--check", "--threads", "4"], cwd=folder, check=True)
    for text, expected in data["tokens"].items():
        actual = subprocess.check_output([CHAT, "--encode", text], cwd=folder)
        if list(map(int, actual.split())) != expected:
            raise ValueError(f"Tokenizer mismatch for {text!r} expected {expected}, got {actual}")
    inputs = subprocess.check_output([CHAT, "--bench-inputs"], cwd=folder)
    if [list(map(int, line.split())) for line in inputs.splitlines()] != data["inputs"]:
        raise ValueError("Native benchmark prompts differ from Hugging Face")
    (folder / "inputs.ids").write_bytes(inputs)
    print(f"{folder.name} passed {len(data['tokens'])} tokenizer cases and 8 ChatML prompts", flush=True)
    return data


def status():
    if not shutil.which("vcgencmd"):
        return {}
    def read(*args):
        return subprocess.check_output(["vcgencmd", *args], text=True).strip().split("=")[1]
    return dict(flags=int(read("get_throttled"), 16), temp=float(read("measure_temp").split("'")[0]),
                hz=int(read("measure_clock", "arm")))


def measure(folder, out, engine, chats, trial, steps):
    name = f"{engine}-{chats}-{trial}"
    program = ROOT / f"probe-{engine}"
    command = [program, "inputs.ids", str(chats), str(steps), "1", engine, "2048"]
    runtime = ROOT / "rt/usr/lib/aarch64-linux-gnu"
    loader = runtime / "ld-linux-aarch64.so.1"
    if engine == "llama" and loader.exists():
        command[:0] = [loader, "--library-path", f"{runtime}:{ROOT / 'bin'}"]
    log = out / (name + ".log")
    err = out / (name + ".err")
    samples = [status()]
    with log.open("wb") as stdout, err.open("wb") as stderr:
        with subprocess.Popen(command, cwd=folder, stdout=stdout, stderr=stderr) as process:
            while True:
                try:
                    process.wait(timeout=1)
                    break
                except subprocess.TimeoutExpired:
                    samples.append(status())
            if process.returncode:
                raise RuntimeError(f"{name} failed ({process.returncode}). See {err}")
    samples.append(status())
    lines = log.read_text().splitlines()
    answers = [list(map(int, line.split()[1:])) for line in lines if line.startswith("ids ")]
    if len(answers) != 8 or any(len(row) != steps for row in answers):
        raise ValueError("Unexpected generation length")
    metrics = {k: float(v) for field in lines[-1].split() for k, v in [field.split("=")] if k != "mode"}
    active = any(s.get("flags", 0) & 15 for s in samples)
    print(f"{name}  {metrics['aggregate_tok_s']:.2f} tok/s  decode {metrics['decode_only_tok_s']:.2f}  "
          f"first {metrics['first_ms']:.1f} ms  peak {metrics['peak_rss_mib']:.1f} MiB"
          + ("  active power/thermal flag" if active else ""), flush=True)
    return dict(engine=engine, chats=chats, trial=trial, metrics=metrics, active=active,
                samples=samples, answers=answers)


def run(folder, args):
    data = verify(folder, not args.skip_check)
    if args.verify_only:
        return
    out = folder / ("paired-" + datetime.now().strftime("%Y%m%d-%H%M%S"))
    out.mkdir()
    print(out, flush=True)
    rows = []
    for chats in args.chats:
        for trial in range(1, args.repeats+1):
            order = ["tiny", "llama"] if trial % 2 else ["llama", "tiny"]
            for engine in order:
                time.sleep(2)
                row = measure(folder, out, engine, chats, trial, args.steps)
                rows.append(row)
                result = dict(model=folder.name, prompts=data["prompts"], inputs=data["inputs"],
                              steps=args.steps, threads=4, runs=rows)
                (out / "results.json").write_text(json.dumps(result, indent=2))
        for engine in ("tiny", "llama"):
            selected = [r for r in rows if r["chats"] == chats and r["engine"] == engine]
            median = statistics.median(r["metrics"]["aggregate_tok_s"] for r in selected)
            same = all(r["answers"] == selected[0]["answers"] for r in selected)
            print(f"{engine}  chats={chats}  median {median:.2f} tok/s  repeatable={same}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", type=Path, nargs="+")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--chats", type=int, nargs="+", choices=(1, 4), default=[1, 4])
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--skip-check", action="store_true", help="Skip only the slow --check after verifying once")
    args = parser.parse_args()
    if args.repeats < 1 or not 2 <= args.steps <= 1900:
        parser.error("Expected positive repeats and 2..1900 steps")
    for model in args.models:
        run(model.resolve(), args)
