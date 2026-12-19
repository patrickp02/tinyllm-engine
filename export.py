"""Detect and pack supported local Hugging Face checkpoints for the Pi CPU engine."""
import argparse
from dataclasses import dataclass
import io
import json
from pathlib import Path
import struct
import unicodedata

import torch
from safetensors.torch import load_file
from tokenizers import Tokenizer
from torch.nn import functional as F


@dataclass(frozen=True)
class Profile:
    magic: bytes
    dim: int
    width: int
    layers: int
    heads: int
    kv_heads: int
    head: int
    vocab: int
    eps: float

    @property
    def qwen(self):
        return self.magic == b"QWENPI01"


PROFILES = (
    Profile(b"SMOLPI01", 576, 1536, 30, 9, 3, 64, 49152, 1e-5),
    Profile(b"SMOLPI02", 960, 2560, 32, 15, 5, 64, 49152, 1e-5),
    Profile(b"QWENPI01", 1024, 3072, 28, 16, 8, 128, 151936, 1e-6),
)
CONTEXT = 2048
NO_THINK = "<think>\n\n</think>\n\n"


def profile(config):
    # Never infer a layout from a directory name or accept an arbitrary model
    # merely because its residual width fits a compiled kernel.
    for p in PROFILES:
        expected = dict(model_type="qwen3" if p.qwen else "llama", hidden_size=p.dim,
                        intermediate_size=p.width, num_hidden_layers=p.layers,
                        num_attention_heads=p.heads, num_key_value_heads=p.kv_heads,
                        vocab_size=p.vocab, hidden_act="silu", tie_word_embeddings=True, rms_norm_eps=p.eps)
        if all(config.get(k) == v for k, v in expected.items()):
            break
    else:
        raise ValueError("Unsupported model. Expected SmolLM 135M, SmolLM2 360M or Qwen3 0.6B")
    if (config.get("head_dim", p.dim // p.heads) != p.head or config.get("max_position_embeddings", 0) < CONTEXT
            or config.get("rope_theta") not in ((1000000,) if p.qwen else (10000, 100000))
            or any(config.get(k) for k in ("rope_scaling", "rope_interleaved", "mlp_bias", "attention_bias",
                                           "sliding_window", "use_sliding_window"))):
        raise ValueError("Incompatible attention, rotary embeddings or bias")
    ids = config.get("bos_token_id"), config.get("eos_token_id")
    allowed_ids = ((151643, 151645),) if p.qwen else ((0, 0), (1, 2))
    if ids not in allowed_ids:
        raise ValueError("Unexpected BOS/EOS IDs")
    return p, config["rope_theta"], ids != (0, 0)


def chat_text(message, system="", qwen=False):
    prefix = f"<|im_start|>system\n{system}<|im_end|>\n" if system else ""
    return prefix + f"<|im_start|>user\n{message}<|im_end|>\n<|im_start|>assistant\n" + (NO_THINK if qwen else "")


QWEN_PATTERN = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}|"
                r" ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")


def normalization_tables(output):
    # Canonical decomposition, combining classes and composition pairs let
    # the Pi normalize Qwen input without linking ICU or installing Python.
    combining, decompositions, pairs = [], [], []
    for cp in range(0x110000):
        c = chr(cp)
        if cc := unicodedata.combining(c):
            combining.append((cp, cc))
        seq = unicodedata.normalize("NFD", c)
        if c == seq:
            continue
        decompositions.append((cp, len(seq), *map(ord, seq)))
        if 0xAC00 <= cp <= 0xD7A3:
            left, right = unicodedata.normalize("NFC", seq[:-1]), seq[-1]
            pairs.append((ord(left), ord(right), cp))
        else:
            pair = unicodedata.decomposition(c).split()
            if len(pair) == 2 and unicodedata.normalize("NFC", c) == c:
                pairs.append((*[int(x, 16) for x in pair], cp))
    for table in (combining, decompositions, pairs):
        output.write(struct.pack("<I", len(table)))
        for row in table:
            output.write(struct.pack(f"<{len(row)}I", *row))


def tokenizer_tables(path, output, p):
    data = json.loads(path.read_text(encoding="utf-8"))
    vocab = data["model"]["vocab"]
    pre = data["pre_tokenizer"]
    steps = pre.get("pretokenizers", [])
    first = ({"type": "Split", "pattern": {"Regex": QWEN_PATTERN}, "behavior": "Isolated", "invert": False}
             if p.qwen else {"type": "Digits", "individual_digits": True})
    if pre["type"] != "Sequence" or len(steps) != 2 or steps[0] != first:
        raise ValueError("Unexpected pre-tokenization rules")
    pre = steps[1]
    special = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<repo_name>", "<reponame>",
               "<file_sep>", "<filename>", "<gh_stars>", "<issue_start>", "<issue_comment>",
               "<issue_closed>", "<jupyter_start>", "<jupyter_text>", "<jupyter_code>",
               "<jupyter_output>", "<jupyter_script>", "<empty_output>"]
    if p.qwen:
        special = special[:3] + ["<|object_ref_start|>", "<|object_ref_end|>", "<|box_start|>", "<|box_end|>",
            "<|quad_start|>", "<|quad_end|>", "<|vision_start|>", "<|vision_end|>", "<|vision_pad|>",
            "<|image_pad|>", "<|video_pad|>", "<tool_call>", "</tool_call>", "<|fim_prefix|>",
            "<|fim_middle|>", "<|fim_suffix|>", "<|fim_pad|>", "<|repo_name|>", "<|file_sep|>",
            "<tool_response>", "</tool_response>", "<think>", "</think>"]
    offset = 151643 if p.qwen else 0
    if (data["model"]["type"] != "BPE" or data.get("normalizer") != ({"type": "NFC"} if p.qwen else None)
            or pre["type"] != "ByteLevel" or pre["add_prefix_space"] or pre.get("use_regex", True) == p.qwen
            or sorted(vocab.values()) != list(range(offset or p.vocab))
            or [(t["id"], t["content"]) for t in data["added_tokens"]] != list(enumerate(special, offset))
            or (not p.qwen and any(vocab.get(piece) != i for i, piece in enumerate(special)))):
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
    if p.qwen:
        for piece in special:
            output.write(struct.pack("<I", len(piece)) + piece.encode("ascii"))
        output.write(bytes(4 * (p.vocab - offset - len(special))))  # unused padded rows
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
    if p.qwen:
        normalization_tables(output)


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


def norm(x, scale, eps):
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps) * scale


def rotary(x, cos, sin):
    a, b = x.chunk(2, dim=-1)
    return torch.cat((a * cos - b * sin, b * cos + a * sin), dim=-1)


@torch.inference_mode()
def export(bundle, folder, shared=True):
    torch.set_num_threads(4)
    p, theta, chat = profile(json.loads((bundle / "config.json").read_bytes()))
    dim, width, head = p.dim, p.width, p.head
    qdim, kv = p.heads * head, p.kv_heads * head
    print(f"{p.magic.decode()}  layers={p.layers} dim={dim} FFN={width} Q={qdim} KV={kv} head={head}", flush=True)
    tables = io.BytesIO()
    tokenizer_tables(bundle / "tokenizer.json", tables, p)
    tokenizer = Tokenizer.from_file(str(bundle / "tokenizer.json"))
    text = "Hello! Count to 123."
    if chat:
        text = chat_text(text, qwen=p.qwen)
    prompt = tokenizer.encode(text, add_special_tokens=False).ids
    length = len(prompt)
    weights = load_file(bundle / "model.safetensors")

    def take(key, *shape):
        tensor = weights.pop(key + ".weight")
        if tuple(tensor.shape) != shape:
            raise ValueError(f"Expected {key} of shape {shape}, got {tensor.shape}")
        return tensor

    embed = take("model.embed_tokens", p.vocab, dim)
    if "lm_head.weight" in weights and not torch.equal(weights.pop("lm_head.weight"), embed):
        raise ValueError("Expected tied output weights")
    freq = 1.0 / theta ** (torch.arange(head // 2, dtype=torch.float32) / (head // 2))
    angles = torch.outer(torch.arange(CONTEXT, dtype=torch.float32), freq)
    cos, sin = angles[:length].cos(), angles[:length].sin()
    folder.mkdir(parents=True, exist_ok=True)
    temporary = folder / "tinyllm.bin.part"
    with temporary.open("wb") as out:
        def write(tensor):
            assert out.tell() % 64 == 0
            out.write(tensor.contiguous().numpy().tobytes())

        def pack(w, rotate=True):
            if rotate:
                w = hadamard(w)
            q, scale = quantize(w)
            rows, cols = q.shape
            write(q.reshape(rows // 4, 4, cols // 16, 16).transpose(1, 2))
            return q, scale

        def project(*matrices):
            w = torch.cat(matrices).float() if len(matrices) > 1 else matrices[0].float()
            q, scale = pack(w)
            write(scale)

            def apply(x, quantized):
                if not quantized:
                    return F.linear(x, w)
                a, factor = quantize(hadamard(x))
                return F.linear(a.float(), q.float()) * factor * scale.T
            return apply

        def attention(x, quantized):
            qkv = qkv_proj(norm(x, attn_scale, p.eps), quantized)
            q, k, v = [t.reshape(1, length, -1, head).transpose(1, 2)
                       for t in qkv.split((qdim, kv, kv), dim=-1)]
            if p.qwen:
                q, k = norm(q, q_norm, p.eps), norm(k, k_norm, p.eps)
            q, k = rotary(q, cos, sin), rotary(k, cos, sin)
            groups = p.heads // p.kv_heads
            y = F.scaled_dot_product_attention(q, k.repeat_interleave(groups, 1),
                                               v.repeat_interleave(groups, 1), is_causal=True)
            return x + o_proj(y.transpose(1, 2).reshape(1, length, qdim), quantized)

        def ffn(x, quantized):
            gate, up = gate_up(norm(x, ffn_scale, p.eps), quantized).chunk(2, dim=-1)
            return x + down(F.silu(gate) * up, quantized)

        out.write((p.magic + bytes([chat, shared, True])).ljust(64, b"\0"))
        source = x = embed[prompt].float().unsqueeze(0)
        if shared:
            q, scale = quantize(x)
            x = q * scale
        else:
            for chunk in embed.split(4096):
                write(chunk.float())
        write(angles.cos())
        write(angles.sin())

        # Run the same short teacher-forced prompt through both the original
        # weights and the W8/A8 reference while each layer is in memory.
        for i in range(p.layers):
            layer = f"model.layers.{i}."
            attn, mlp = layer + "self_attn.", layer + "mlp."
            attn_scale = take(layer + "input_layernorm", dim).float()
            write(attn_scale)
            if p.qwen:
                q_norm = take(attn + "q_norm", head).float()
                k_norm = take(attn + "k_norm", head).float()
                write(q_norm)
                write(k_norm)
            qkv_proj = project(take(attn + "q_proj", qdim, dim), take(attn + "k_proj", kv, dim),
                               take(attn + "v_proj", kv, dim))
            o_proj = project(take(attn + "o_proj", dim, qdim))
            source, x = attention(source, False), attention(x, True)
            ffn_scale = take(layer + "post_attention_layernorm", dim).float()
            write(ffn_scale)
            gate_up = project(take(mlp + "gate_proj", width, dim), take(mlp + "up_proj", width, dim))
            down = project(take(mlp + "down_proj", dim, width))
            source, x = ffn(source, False), ffn(x, True)
        final_scale = take("model.norm", dim).float()
        write(final_scale)
        if weights:
            raise ValueError(f"Unexpected checkpoint tensors: {list(weights)[:3]}")
        # Keep even Qwen's 152k-row tied head bounded in working memory.
        a, factor = quantize(norm(x, final_scale, p.eps))
        source = norm(source, final_scale, p.eps)
        scales, refs, base = [], [], []
        for chunk in embed.split(4096):
            w = chunk.float()
            q, scale = pack(w, rotate=False)
            scales.append(scale)
            refs.append(F.linear(a.float(), q.float()) * factor * scale.T)
            base.append(F.linear(source, w))
        write(torch.cat(scales))
        logits, original = torch.cat(refs, -1), torch.cat(base, -1)
        if not torch.isfinite(logits).all():
            raise ValueError("Nonfinite reference logits")
        out.write(tables.getbuffer())

    reference = folder / "reference.bin.part"
    with reference.open("wb") as out:
        out.write(struct.pack(f"<{length + 1}I", length, *prompt))
        out.write(logits.contiguous().numpy().tobytes())
    temporary.replace(folder / "tinyllm.bin")
    reference.replace(folder / "reference.bin")
    matches = (original.argmax(-1) == logits.argmax(-1)).sum().item()
    cosine = F.cosine_similarity(original, logits, dim=-1).mean()
    print(f"Wrote {folder}, source vs W8/A8 probe mean cosine {cosine:.6f}, greedy matches {matches}/{length}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Local Hugging Face snapshot")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fp32-embedding", action="store_true", help="Keep a separate unquantized input table")
    args = parser.parse_args()
    export(args.model, args.output, not args.fp32_embedding)
