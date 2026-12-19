"""Decode benchmark replies on the export host, using the source model tokenizers."""
import argparse
import csv
from functools import reduce
from operator import or_
import json
from pathlib import Path
from statistics import median

from tokenizers import Tokenizer


def report(files, root, output):
    output.mkdir(exist_ok=True, parents=True)
    results = []
    replies = ["# Greedy replies on Raspberry Pi 5", "",
               "Each pair shows the first trial. Text stops at the first end marker or the decision limit. "
               "A cut-off sentence can mean the generation limit was reached.", ""]
    for path in files:
        data = json.loads(path.read_bytes())
        name = data["model"]
        tok = Tokenizer.from_file(str(root / name / "tokenizer.json"))
        eos = {tok.token_to_id("<|im_end|>"), tok.token_to_id("<|endoftext|>")}

        def visible(ids):
            return ids[:next((i for i, item in enumerate(ids) if item in eos), len(ids))]

        for run in data["runs"]:
            samples = [s for s in run["samples"] if s]
            results.append(dict(model=name, engine=run["engine"], chats=run["chats"], trial=run["trial"],
                                input_tokens=sum(map(len, data["inputs"])), threads=data["threads"],
                                steps=data["steps"], **{k: run["metrics"][k] for k in
                                ("aggregate_tok_s", "decode_only_tok_s", "first_ms", "peak_rss_mib",
                                 "wall_s", "cpu_s", "tok_per_cpu_s")},
                                active_flags=hex(reduce(or_, (s["flags"] & 15 for s in samples))) if samples else "",
                                max_c=max((s["temp"] for s in samples), default=""),
                                min_clock_mhz=min((s["hz"]/1e6 for s in samples), default=""),
                                max_clock_mhz=max((s["hz"]/1e6 for s in samples), default="")))
        for n in sorted({r["chats"] for r in data["runs"]}):
            comparison = []
            for engine in ("tiny", "llama"):
                runs = [r for r in data["runs"] if r["engine"] == engine and r["chats"] == n]
                if not runs:
                    raise ValueError("Missing an engine in the paired results")
                comparison.append([visible(row) for row in runs[0]["answers"]])
                values = [median(r["metrics"][key] for r in runs)
                          for key in ["aggregate_tok_s", "decode_only_tok_s", "first_ms", "peak_rss_mib"]]
                print(name, n, engine, *(f"{v:.2f}" for v in values),
                      "repeatable", all(r["answers"] == runs[0]["answers"] for r in runs))
            same = sum(a == b for a, b in zip(*comparison))
            print("identical visible replies", same, "/", len(data["prompts"]))
            replies.extend([f"## {name} with {n} " + ("chat" if n == 1 else "chats"), "",
                            f"{same} of {len(data['prompts'])} visible replies matched token for token.", ""])
            for prompt, ours, theirs in zip(data["prompts"], *comparison):
                replies.extend([f"### {prompt}", ""])
                for label, ids in (("TinyLLM", ours), ("llama.cpp", theirs)):
                    replies.extend([f"**{label}**", ""])
                    replies.extend(("    " + line).rstrip() for line in tok.decode(ids).splitlines())
                    replies.append("")
    with (output / "measurements.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    (output / "replies.md").write_text("\n".join(replies).rstrip()+"\n", encoding="utf8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("results", nargs="+", type=Path)
    args = parser.parse_args()
    report(args.results, args.sources, args.output)
