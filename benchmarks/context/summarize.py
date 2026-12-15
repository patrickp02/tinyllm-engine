"""Summarize finished runs, verifying timed decisions and decoding before EOS."""
import csv
import json
import re
import sys
from pathlib import Path
from statistics import median
from tokenizers import Tokenizer
from inputs import original, questions

def fields(line):
    return dict(x.split("=", 1) for x in line.split())

def measure(path, tok):
    name = path.stem.split("-")[0]
    lines = path.read_text().splitlines()
    info = {"task": name, **fields(lines[0]), **fields(lines[-1])}
    n, steps, rounds, count = [int(info[k]) for k in ("chats", "steps", "rounds", "prompts")]
    times = [fields(s) for s in lines if s.startswith("round=")]
    assert len(times) == rounds and int(info["timed_tokens"]) == steps * rounds * count
    assert abs(count * steps / median(float(t["seconds"]) for t in times)
               - float(info["aggregate_tok_s"])) < 0.02
    assert abs(count * (steps-1) / median(float(t["decode_s"]) for t in times)
               - float(info["decode_only_tok_s"])) < 0.02
    assert abs(float(info["cpu_s"]) / float(info["wall_s"]) * 25 - float(info["cpu_pct"])) < 0.01
    for i in range(3):
        info[f"round_{i+1}_s"] = times[i]["seconds"] if i < rounds else ""
    err = path.with_suffix(".err").read_text()
    for key, label in [("kv", "KV"), ("compute", "compute"), ("repack", "CPU_REPACK model")]:
        match = re.search(label + r" buffer size =\s*([0-9.]+) MiB", err)
        info[key+"_mib"] = match.group(1) if match else ""
    if info["mode"] != "tiny":
        assert info["kv_mib"] and info["compute_mib"] and bool(info["repack_mib"]) == (info["mode"] != "lean")
    status = path.with_suffix(".status").read_text()
    stamps = re.findall(r"^\d{4}-.*", status, re.M)
    info["start"] = stamps[0]
    info["end"] = stamps[-1]
    samples = path.with_suffix(".thermal")
    if samples.exists():
        status += samples.read_text()
    temps = re.findall(r"temp=([\d.]+)", status)
    info["start_c"] = temps[0] if temps else ""
    info["max_sampled_c"] = max(map(float, temps)) if temps else ""
    info["flags"] = " ".join(sorted(set(re.findall(r"throttled=(0x[0-9a-f]+)", status))))
    rows = []
    for s in lines:
        if not s.startswith("ids "):
            continue
        ids = list(map(int, s.split()[1:]))
        assert len(ids) == steps and all(0 <= i < 49152 for i in ids)
        cut = next((j for j, i in enumerate(ids) if i in (0, 2)), steps)
        rows.append((tok.decode(ids[:cut]), cut, cut == steps))
    assert len(rows) == count and count % n == 0
    return info, rows

def hit(text, key):
    # Count only a standalone answer in the opening sentence or line.
    first = re.split(r"[.!?\n]", text.strip(), maxsplit=1)[0]
    return int(bool(re.search(r"\b" + re.escape(key) + r"\b", first, re.I)))

def write(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)

def report(src, dest, tok):
    dest.mkdir(exist_ok=True, parents=True)
    stats, replies = [], {}
    for path in sorted(src.glob("*.log")):
        info, rows = measure(path, tok)
        stats.append(info)
        replies[path.stem] = rows
    write(dest/"measurements.csv", stats)
    with (dest/"tokens.jsonl").open("w", encoding="ascii", newline="\n") as f:
        for path in sorted(src.glob("*.log")):
            rows = [list(map(int, s.split()[1:])) for s in path.read_text().splitlines() if s.startswith("ids ")]
            print(json.dumps({"run": path.stem, "ids": rows}, separators=(",", ":")), file=f)
    labels = ["tiny", "matched", "original"]
    notes = ["# Same prompts, three runs", "",
             "TinyLLM uses W8/A8. Both llama.cpp runs use Q8_0. Matched uses 48-token batches and independent caches. Original uses the previous pooled cache and batch limits. Each block shows the text before the first stop token. A reply marked **limit** reached the 96-token cap.", ""]
    _, prompts = original()
    for i, prompt in enumerate(prompts):
        notes += [f"## {i+1}. {prompt}", ""]
        for label, title in zip(labels, ["TinyLLM", "llama.cpp matched", "llama.cpp original"]):
            text, length, clipped = replies[f"short-1-96-{label}-2048"][i]
            suffix = " (limit)" if clipped else ""
            notes += [f"**{title}**{suffix}", "", "~~~text", text, "~~~", ""]
    (dest/"answers.md").write_bytes(("\n".join(notes)).encode("utf-8"))
    scored = []
    for task in ["quiz", "64", "1024", "1920"]:
        for i, (q, key) in enumerate(questions if task == "quiz" else
                [(f"What color is the {name} station flag? Reply with one word.", color)
                 for name, color in zip(["Oak", "Pine", "Elm", "Ash"], ["red", "blue", "green", "yellow"])]):
            if task == "quiz":
                q += " Reply with just the answer, using digits for numbers."
            row = {"task": task, "item": i+1, "question": q, "expected": key}
            for label in labels:
                text, length, clipped = replies[f"{task}-4-32-{label}-2048"][i]
                row[label+"_hit"] = hit(text, key)
                row[label+"_limit"] = int(clipped)
                row[label+"_answer"] = text
            scored.append(row)
    for task in ["quiz", "64", "1024", "1920"]:
        sub = [r for r in scored if r["task"] == task]
        print(task, {k: sum(r[k+"_hit"] for r in sub) for k in labels})
    write(dest/"checks.csv", scored)

if __name__ == "__main__":
    report(Path(sys.argv[1]), Path(sys.argv[2]), Tokenizer.from_file(sys.argv[3]))
