"""Generate identical token IDs using the pinned SmolLM tokenizer."""
from pathlib import Path
import re
import sys
from tokenizers import Tokenizer

questions = [
    ("What is 7 plus 5?", "12"),
    ("What is 17 minus 9?", "8"),
    ("What is 6 times 7?", "42"),
    ("What is 24 divided by 3?", "8"),
    ("How many minutes are in two hours?", "120"),
    ("How many sides does a triangle have?", "3"),
    ("How many days are in a week?", "7"),
    ("How many months are in a year?", "12"),
    ("What is the capital of France?", "Paris"),
    ("What is the capital of Japan?", "Tokyo"),
    ("Which planet is known as the Red Planet?", "Mars"),
    ("What is the chemical formula for water?", "H2O"),
    ("What is the opposite of hot?", "cold"),
    ("What is the opposite of up?", "down"),
    ("What is the plural of mouse?", "mice"),
    ("What is the first letter of banana?", "b"),
    ("A box contains a red ball and a blue pen. What color is the pen?", "blue"),
    ("Maya owns a rabbit. Leo owns a cat. Who owns the cat?", "Leo"),
    ("The meeting is on Friday. What day is the meeting?", "Friday"),
    ("The code is 473. What is the code?", "473"),
    ("Reply with the word pear.", "pear"),
    ("What comes next in this sequence: 2, 4, 6, 8?", "10"),
    ("Which number is larger, 13 or 31?", "31"),
    ("What day comes after Tuesday?", "Wednesday"),
]

def original():
    cpp = (Path(__file__).resolve().parents[2] / "src/main.cpp").read_text()
    system = cpp.split('system_text = "')[1].split('"')[0]
    prompts = re.findall('"([^"]+)"', cpp.split('prompts = {')[1].split('};')[0])
    assert len(prompts) == 8
    return system, prompts

def generate(tok):
    system, prompts = original()
    def encode(text):
        return tok.encode(text, add_special_tokens=False).ids
    def chat(prompt):
        return encode(f"<|im_start|>system\n{system}<|im_end|>\n"
                      f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n")
    def save(name, rows):
        Path(name+".ids").write_text("".join(" ".join(map(str, row))+"\n" for row in rows))
    short = list(map(chat, prompts))
    assert sum(map(len, short)) == 276
    save("short", short)
    save("quiz", [chat(q + " Reply with just the answer, using digits for numbers.") for q, _ in questions])
    for size in (64, 1024, 1920):
        rows = []
        for i, (name, color) in enumerate(zip(["Oak", "Pine", "Elm", "Ash"], ["red", "blue", "green", "yellow"])):
            start = encode(f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n"
                           f"Read the field notes from {name} station.\nThe {name} station flag is {color}.\n")
            end = encode(f"\nWhat color is the {name} station flag? Reply with one word.<|im_end|>\n<|im_start|>assistant\n")
            body = encode("".join(f"Entry {j}. The team recorded {10+(j+3*i)%15} birds near the {['river','hill','lake','forest'][(i+j)%4]}.\n"
                                  for j in range(180)))
            row = start + body[:size-len(start)-len(end)] + end
            assert len(row) == size
            rows.append(row)
        save(str(size), rows)

if __name__ == "__main__":
    generate(Tokenizer.from_file(sys.argv[1]))
