"""Export a local Hugging Face SmolLM or SmolLM2 135M safetensors snapshot for Pi 5."""
import argparse
import json
from pathlib import Path
import struct
import unicodedata

import torch
from safetensors.torch import load_file
from tokenizers import Tokenizer
from torch.nn import functional as F


def profile(config):
    expected = dict(model_type="llama", hidden_size=576, intermediate_size=1536, num_hidden_layers=30,
                    num_attention_heads=9, num_key_value_heads=3, vocab_size=49152, hidden_act="silu",
                    tie_word_embeddings=True, rms_norm_eps=1e-5)
    for key, value in expected.items():
        if config.get(key) != value:
            raise ValueError(f"Expected SmolLM-135M {key}={value}")
    if (config.get("head_dim", 64) != 64 or config.get("max_position_embeddings", 0) < 2048
            or config.get("rope_theta") not in (10000, 100000)
            or any(config.get(k) for k in ("rope_scaling", "rope_interleaved", "mlp_bias", "attention_bias"))):
        raise ValueError("Incompatible attention, rotary embeddings or bias")
    ids = config.get("bos_token_id"), config.get("eos_token_id")
    if ids not in ((0, 0), (1, 2)):
        raise ValueError("Expected SmolLM base or ChatML token IDs")
    return config["rope_theta"], ids == (1, 2)


def tokenizer_tables(path, output):
    data = json.loads(path.read_text(encoding="utf-8"))
    vocab = data["model"]["vocab"]
    pre = data["pre_tokenizer"]
    steps = pre.get("pretokenizers", [])
    if (pre["type"] != "Sequence" or len(steps) != 2
            or steps[0] != {"type": "Digits", "individual_digits": True}):
        raise ValueError("Expected SmolLM individual digits before ByteLevel")
    pre = steps[1]
    special = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<repo_name>", "<reponame>",
               "<file_sep>", "<filename>", "<gh_stars>", "<issue_start>", "<issue_comment>",
               "<issue_closed>", "<jupyter_start>", "<jupyter_text>", "<jupyter_code>",
               "<jupyter_output>", "<jupyter_script>", "<empty_output>"]
    if (data["model"]["type"] != "BPE" or data.get("normalizer") is not None
            or pre["type"] != "ByteLevel" or pre["add_prefix_space"] or not pre.get("use_regex", True)
            or sorted(vocab.values()) != list(range(49152))
            or any(vocab.get(piece) != i for i, piece in enumerate(special))):
        raise ValueError("Unsupported tokenizer or special token IDs")
    # Reverse the ByteLevel alphabet, including whitespace encoded above U+00FF.
    visible = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
    alphabet = {chr(b): b for b in visible}
    for b in range(256):
        if b not in visible:
            alphabet[chr(256 + len(alphabet) - len(visible))] = b
    for piece, idx in sorted(vocab.items(), key=lambda item: item[1]):
        raw = bytes(alphabet[c] for c in piece)
        output.write(struct.pack("<I", len(raw)) + raw)
    merges = data["model"]["merges"]
    output.write(struct.pack("<I", len(merges)))
    for pair in merges:
        a, b = pair.split(" ") if isinstance(pair, str) else pair
        output.write(struct.pack("<III", vocab[a], vocab[b], vocab[a+b]))
    # Compact Unicode category boundaries for the GPT-2 pre-tokenization pattern.
    ranges = []
    for cp in range(0x110000):
        c = chr(cp)
        kind = 0 if c.isspace() and cp not in range(28, 32) else {"L": 1, "N": 2}.get(unicodedata.category(c)[0], 3)
        if not ranges or ranges[-1][1] != kind:
            ranges.append((cp, kind))
    output.write(struct.pack("<I", len(ranges)))
    for start, kind in ranges:
        output.write(struct.pack("<II", start, kind))


def quantize(x):
    scale = x.abs().amax(-1, keepdim=True) / 127
    scale[scale == 0] = 1
    return (x / scale).round().clamp(-127, 127).to(torch.int8), scale


def hadamard(x):
    """Apply orthogonal 64-channel Walsh-Hadamard blocks before rounding."""
    y = x
    for stride in (1, 2, 4, 8, 16, 32):
        a, b = y.reshape(-1, 2, stride).unbind(1)
        y = torch.stack((a + b, a - b), dim=1)
    return y.reshape_as(x) / 8


def norm(x, scale):
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-5) * scale


def rotary(x, cos, sin):
    a, b = x.chunk(2, dim=-1)
    return torch.cat((a * cos - b * sin, b * cos + a * sin), dim=-1)


@torch.inference_mode()
def export(bundle, folder, shared=True):
    torch.set_num_threads(4)
    theta, chat = profile(json.loads((bundle / "config.json").read_bytes()))
    weights = load_file(bundle / "model.safetensors")
    tokenizer = Tokenizer.from_file(str(bundle / "tokenizer.json"))
    text = "Hello! Count to 123."
    if chat:
        text = f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n"
    prompt = tokenizer.encode(text, add_special_tokens=False).ids
    length = len(prompt)

    def take(key, *shape):
        tensor = weights.pop(key + ".weight").float()
        if tuple(tensor.shape) != shape:
            raise ValueError(f"Expected {key} of shape {shape}, got {tensor.shape}")
        return tensor

    folder.mkdir(parents=True, exist_ok=True)
    # Compute the reference alongside the export, keeping only one layer's
    # dequantized projections resident at a time.
    with (folder / "tinyllm.bin").open("wb") as out:
        def write(tensor):
            assert out.tell() % 64 == 0
            out.write(tensor.contiguous().numpy().tobytes())

        def project(x, *matrices, rotate=True):
            w = torch.cat(matrices) if len(matrices) > 1 else matrices[0]
            if rotate:
                x, w = hadamard(x), hadamard(w)
            q, scale = quantize(w)
            rows, cols = q.shape
            write(q.reshape(rows // 4, 4, cols // 16, 16).transpose(1, 2))
            write(scale)
            a, factor = quantize(x)
            return F.linear(a.float(), q.float()) * factor * scale.T

        out.write((b"SMOLPI01" + bytes([chat, shared, True])).ljust(64, b"\0"))
        embed = take("model.embed_tokens", 49152, 576)
        if "lm_head.weight" in weights and not torch.equal(weights.pop("lm_head.weight"), embed):
            raise ValueError("Expected tied output weights")
        x = embed[prompt].unsqueeze(0)
        if shared:
            q, scale = quantize(x)
            x = q * scale
        else:
            write(embed)
        freq = 1.0 / theta ** (torch.arange(32, dtype=torch.float32) / 32)
        angles = torch.outer(torch.arange(2048, dtype=torch.float32), freq)
        write(angles.cos())
        write(angles.sin())
        cos, sin = angles[:length].cos(), angles[:length].sin()

        for i in range(30):
            layer = f"model.layers.{i}."
            attn, mlp = layer + "self_attn.", layer + "mlp."
            scale = take(layer + "input_layernorm", 576)
            write(scale)
            qkv = project(norm(x, scale), take(attn + "q_proj", 576, 576),
                          take(attn + "k_proj", 192, 576), take(attn + "v_proj", 192, 576))
            q, k, v = [t.reshape(1, length, -1, 64).transpose(1, 2)
                       for t in qkv.split((576, 192, 192), dim=-1)]
            q, k = rotary(q, cos, sin), rotary(k, cos, sin)
            y = F.scaled_dot_product_attention(q, k.repeat_interleave(3, 1),
                                               v.repeat_interleave(3, 1), is_causal=True)
            x = x + project(y.transpose(1, 2).reshape(1, length, 576), take(attn + "o_proj", 576, 576))
            scale = take(layer + "post_attention_layernorm", 576)
            write(scale)
            gate, up = project(norm(x, scale), take(mlp + "gate_proj", 1536, 576),
                               take(mlp + "up_proj", 1536, 576)).chunk(2, dim=-1)
            x = x + project(F.silu(gate) * up, take(mlp + "down_proj", 576, 1536))
        scale = take("model.norm", 576)
        write(scale)
        logits = project(norm(x, scale), embed, rotate=False)
        if weights:
            raise ValueError(f"Unexpected checkpoint tensors: {list(weights)[:3]}")
        tokenizer_tables(bundle / "tokenizer.json", out)

    with (folder / "reference.bin").open("wb") as out:
        out.write(struct.pack(f"<{length + 1}I", length, *prompt))
        out.write(logits.contiguous().numpy().tobytes())
    print(f"Wrote model and reference to {folder} ({'ChatML' if chat else 'completion'})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Local Hugging Face snapshot")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fp32-embedding", action="store_true", help="Keep a separate unquantized input table")
    args = parser.parse_args()
    export(args.model, args.output, not args.fp32_embedding)
