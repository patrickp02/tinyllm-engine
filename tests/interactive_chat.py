"""Exercise live chat controls with a local native executable and converted model."""
import argparse
from pathlib import Path
import subprocess


def check(exe, model, threads):
    def run(*args, lines=()):
        text = "\n".join([*lines, "/quit", ""])
        return subprocess.check_output(
            [str(exe), "--model", str(model), "--threads", str(threads), *args],
            input=text.encode(), timeout=90,
        ).replace(b"\r\n", b"\n")

    def replies(output):
        return [part.removeprefix(b"Assistant: ") for part in output.split(b"\nYou: ")
                if part.startswith(b"Assistant: ")]

    prompt = "Write a short story about a dog named Milo."
    controls = ["temp 0.65", "top-k 30", "top-p 0.9", "repeat-penalty 1.1", "repeat-last-n 32",
                "frequency-penalty 0.05", "presence-penalty 0.1", "tokens 24", "seed 42"]
    flags = [arg for item in controls for arg in ("--" + item).split()]
    one = run(*flags, "--prompt", prompt).removeprefix(b"Assistant: ").removesuffix(b"\n")
    interactive = run(lines=["/help", *("/" + s for s in controls), "/top-p 1.2", "/settings",
                             prompt, "/reset", prompt])
    assert b"Top-p must be in (0, 1]" in interactive
    assert b"temp=0.65 top-k=30 top-p=0.9 repeat-penalty=1.1 repeat-last-n=32" in interactive
    assert one and replies(interactive) == [one, one]

    # Changing settings between replies must not add messages or clear the cache.
    follow = "What was the dog's name?"
    greedy = ["--temperature", "0", "--tokens", "16"]
    expected = replies(run(*greedy, lines=[prompt, follow]))
    changed = replies(run(*greedy, lines=[prompt, "/temp 0.8", "/top-k 1", follow, "/reset", follow]))
    assert len(expected) == 2 and len(changed) == 3 and expected == changed[:2]
    assert changed[2] == replies(run(*greedy, lines=[follow]))[0]

    # A penalty set without leaving chat must also apply in greedy mode.
    penalized = run(*greedy, "--repeat-penalty", "1.2", "--prompt", prompt)
    live = run(*greedy, lines=[prompt, "/reset", "/repeat-penalty 1.2", prompt])
    assert replies(live) == [expected[0], penalized.removeprefix(b"Assistant: ").removesuffix(b"\n")]
    print(f"{model} passed live sampling, history, reset, validation and greedy penalty checks")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exe", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    check(args.exe.resolve(), args.model.resolve(), args.threads)
