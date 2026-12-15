"""Read reference and Pi runs, verify their IDs and reproduce the report."""
import csv
import re
import sys
from statistics import median
from pathlib import Path
from quality import Tokenizer, cases, hit

def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

def load(path):
    return [list(map(int, line.split())) for line in path.read_text().splitlines()]

def visible(ids, include_stop=False):
    for i, x in enumerate(ids):
        if x in (0, 2):
            return ids[:i+int(include_stop)]
    return ids

def quality(data, out, tok):
    prompts = cases(tok)
    ref = load(data/"reference.ids")
    normal = load(data/"eval.ids")
    half = load(data/"eval16.ids")
    assert normal == load(data/"evalbase.ids")
    assert len(ref) == len(normal) == len(half) == len(prompts) == 56
    rows = []
    for i, ((question, key, ids), original, a, b) in enumerate(zip(prompts, ref, normal, half)):
        assert original[:-32] == [len(ids)] + ids and len(a) == len(b) == 64
        target = original[-32:]
        forced = visible(target, True)
        row = dict(item=i+1, question=question, answer=key, positions=len(forced))
        for k, result in (("source", target), ("fp32_kv", a), ("fp16_kv", b)):
            text = tok.decode(visible(result[:32]))
            row[k] = text
            row[k+"_hit"] = hit(text, key) if key else ""
            if k != "source":
                row[k+"_agree"] = sum(x == y for x, y in zip(forced, result[32:]))
        rows.append(row)
    write_csv(out/"quality.csv", rows)
    for k in ["source", "fp32_kv", "fp16_kv"]:
        print(k, "first/extra", sum(r[k+"_hit"] for r in rows[8:32]), sum(r[k+"_hit"] for r in rows[32:]))
        if k != "source":
            print("identical to source", sum(r[k] == r["source"] for r in rows),
                  "forced agreement", sum(r[k+"_agree"] for r in rows), "/", sum(r["positions"] for r in rows))
    print("FP16 vs FP32 cache identical", sum(r["fp32_kv"] == r["fp16_kv"] for r in rows))
    print("Changed hits", [(r["item"],r["fp32_kv_hit"],r["fp16_kv_hit"]) for r in rows if r["fp32_kv_hit"] != r["fp16_kv_hit"]])

def timing(src, out):
    rows, decisions = [], {}
    for path in sorted(src.glob("*.log")):
        tag, task, chats, variant = path.stem.split("-")
        lines = path.read_text().splitlines()
        info = dict(field.split("=") for field in lines[-1].split())
        assert info["mode"] == "tiny" and info["steps"] == "32" and info["chats"] == chats
        answers = [list(map(int, s.split()[1:])) for s in lines if s.startswith("ids ")]
        assert len(answers) == int(info["prompts"]) and all(len(a)==32 for a in answers)
        group = task, chats, variant in ("half","compact")
        assert decisions.setdefault(group, answers) == answers
        status = path.with_suffix(".status").read_text()
        clocks = [int(c) for c in re.findall(r"frequency\(0\)=(\d+)",status)]
        row = dict(run=tag, task=task, variant=variant, start=status.splitlines()[0],
                   min_hz=min(clocks), max_hz=max(clocks),
                   max_temp_c=max(map(float, re.findall(r"temp=([0-9.]+)", status))),
                   flags=" ".join(sorted(set(re.findall(r"throttled=(0x[0-9a-f]+)",status)))))
        row.update({k: v for k,v in info.items() if k != "mode"})
        rows.append(row)
    if not rows:
        raise ValueError("Missing timing logs in " + str(src))
    write_csv(out/"timings.csv", rows)
    for key in sorted(set((r["task"],r["chats"],r["variant"]) for r in rows)):
        selected = [r for r in rows if (r["task"],r["chats"],r["variant"]) == key]
        print(*key, len(selected), *(round(median(float(r[k]) for r in selected),2) for k in
              ("aggregate_tok_s","decode_only_tok_s","first_ms","peak_rss_mib","cpu_pct")),
              "active flags",sum(any(int(v,16) & 15 for v in r["flags"].split()) for r in selected))

if __name__ == "__main__":
    data, out = map(Path, sys.argv[1:3])
    out.mkdir(exist_ok=True, parents=True)
    quality(data, out, Tokenizer.from_file(sys.argv[3]))
    timing(data/"runs", out)
