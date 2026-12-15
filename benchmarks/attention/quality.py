"""Compare Pi greedy IDs with the original, unquantized SmolLM checkpoint."""
from pathlib import Path
import json
import sys

import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from tokenizers import Tokenizer

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / "benchmarks/context"))
from inputs import original, questions
from summarize import hit

extra = [
    ("What is 2 plus 2?", "4"), ("What is 9 minus 4?", "5"),
    ("What is 3 times 4?", "12"), ("What is 20 divided by 5?", "4"),
    ("How many seconds are in one minute?", "60"),
    ("How many sides does a square have?", "4"),
    ("How many legs does a spider have?", "8"),
    ("How many hours are in a day?", "24"),
    ("What is the capital of Italy?", "Rome"),
    ("What is the capital of Canada?", "Ottawa"),
    ("What planet do we live on?", "Earth"),
    ("What is the chemical symbol for gold?", "Au"),
    ("What is the opposite of left?", "right"),
    ("What is the opposite of open?", "closed"),
    ("What is the plural of child?", "children"),
    ("What is the first letter of apple?", "a"),
    ("A green car is next to a pink bus. What color is the car?", "green"),
    ("Ava likes tea. Tom likes coffee. Who likes tea?", "Ava"),
    ("The concert is in April. What month is the concert?", "April"),
    ("The number is 819. What is the number?", "819"),
    ("Reply with the word mango.", "mango"),
    ("What comes next in this sequence: 5, 10, 15, 20?", "25"),
    ("Which number is smaller, 86 or 68?", "68"),
    ("What day comes before Friday?", "Thursday"),
]

def cases(tok):
    system, chats = original()
    result = []
    for q, key in [(q, "") for q in chats] + questions + extra:
        if key:
            q += " Reply with just the answer, using digits for numbers."
        text = (f"<|im_start|>system\n{system}<|im_end|>\n"
                f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n")
        result.append((q, key, tok.encode(text, add_special_tokens=False).ids))
    return result

def rms(x, w):
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-5) * w

@torch.inference_mode()
def generate(src, data):
    # The pinned 30-layer checkpoint ties the embedding and output weights.
    # Evaluate in float32 without activation/weight quantization or rotation
    # of the quantizer basis. RoPE still applies to queries and keys.
    torch.set_num_threads(4)
    cfg = json.loads((src/"config.json").read_text())
    assert cfg["rope_theta"] == 10000 and cfg["num_hidden_layers"] == 30
    w = {k.removesuffix(".weight"): v.float()
         for k, v in load_file(src/"model.safetensors").items()}
    embed = w["model.embed_tokens"]
    if "lm_head" in w:
        assert torch.equal(w["lm_head"], embed)
    freq = 10000.0 ** (-torch.arange(0, 64, 2).float() / 64)
    result = []
    for start in range(0, len(data), 8):
        rows = [torch.tensor(row[2]) for row in data[start:start+8]]
        lengths = torch.tensor([len(row) for row in rows])
        ids = torch.nn.utils.rnn.pad_sequence(rows, batch_first=True)
        b, width = ids.shape
        valid = torch.arange(width)[None, :] < lengths[:, None]
        cache = {}
        outputs = []
        for t in range(32):
            if t:
                valid = F.pad(valid, (0, 1), value=True)
                pos = lengths[:, None] + t-1
            else:
                pos = torch.arange(width)[None, :].expand(b, -1)
            angles = pos[:, None, :, None] * freq
            cos, sin = angles.cos(), angles.sin()
            def rope(z):
                a, c = z.chunk(2, -1)
                return torch.cat([a*cos-c*sin, c*cos+a*sin], -1)
            x = embed[ids]
            for layer in range(30):
                prefix = f"model.layers.{layer}."
                a = prefix+"self_attn."
                m = prefix+"mlp."
                h = rms(x, w[prefix+"input_layernorm"])
                def project(name):
                    return F.linear(h, w[a+name+"_proj"]).view(b, ids.shape[1], -1, 64).transpose(1, 2)
                q, k, v = rope(project("q")), rope(project("k")), project("v")
                if t:
                    k = torch.cat([cache[layer][0], k], 2)
                    v = torch.cat([cache[layer][1], v], 2)
                cache[layer] = (k, v)
                att = F.scaled_dot_product_attention(
                    q, k.repeat_interleave(3, 1), v.repeat_interleave(3, 1),
                    attn_mask=valid[:, None, None, :] if t else None, is_causal=not t)
                x = x + F.linear(att.transpose(1, 2).reshape_as(x), w[a+"o_proj"])
                h = rms(x, w[prefix+"post_attention_layernorm"])
                x = x + F.linear(F.silu(F.linear(h, w[m+"gate_proj"])) *
                                 F.linear(h, w[m+"up_proj"]), w[m+"down_proj"])
            last = x[:, -1] if t else x[torch.arange(b), lengths-1]
            logits = F.linear(rms(last, w["model.norm"]), embed)
            logits[:, 1] = -torch.inf
            logits[:, 3:17] = -torch.inf
            ids = logits.argmax(-1, keepdim=True)
            outputs.append(ids)
        result.extend(torch.cat(outputs, 1).tolist())
    return result

def save(src, folder):
    tok = Tokenizer.from_file(str(src/"tokenizer.json"))
    rows = cases(tok)
    folder.mkdir(exist_ok=True, parents=True)
    outputs = generate(src, rows)
    with (folder/"reference.ids").open("w", newline="\n") as f:
        for (_, _, ids), answer in zip(rows, outputs):
            print(len(ids), *ids, *answer, file=f)

if __name__ == "__main__":
    save(Path(sys.argv[1]), Path(sys.argv[2]))
