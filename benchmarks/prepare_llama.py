"""Prepare Q8_0 weights and identical ChatML inputs for the b13298 timing adapter."""
import argparse
import json
from pathlib import Path
import re

import gguf
from safetensors.torch import load_file
from tokenizers import Tokenizer


def prepare(src, out):
    cfg = json.loads((src / "config.json").read_bytes())
    if (cfg["hidden_size"], cfg["num_hidden_layers"], cfg["rope_theta"], cfg["eos_token_id"]) != (576, 30, 10000, 2):
        raise ValueError("Use the documented SmolLM-135M-Instruct revision")
    tok = Tokenizer.from_file(str(src / "tokenizer.json"))
    out.mkdir(exist_ok=True, parents=True)
    cpp = (Path(__file__).resolve().parents[1] / "src" / "main.cpp").read_text(encoding="utf-8")
    system = cpp.split('system_text = "')[1].split('"')[0]
    prompts = re.findall('"([^"]+)"', cpp.split('prompts = {')[1].split('};')[0])
    if len(prompts) != 8:
        raise ValueError("Expected the eight native benchmark prompts")
    with (out / "inputs.txt").open("w", encoding="ascii", newline="\n") as f:
        for prompt in prompts:
            text = (f"<|im_start|>system\n{system}<|im_end|>\n"
                    f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n")
            print(*tok.encode(text, add_special_tokens=False).ids, file=f)

    writer = gguf.GGUFWriter(out / "smol.gguf", "llama")
    writer.add_name("SmolLM-135M-Instruct")
    writer.add_context_length(2048)
    writer.add_embedding_length(576)
    writer.add_block_count(30)
    writer.add_feed_forward_length(1536)
    writer.add_head_count(9)
    writer.add_head_count_kv(3)
    writer.add_layer_norm_rms_eps(1e-5)
    writer.add_rope_freq_base(10000.)
    writer.add_rope_dimension_count(64)
    writer.add_file_type(7)  # MOSTLY_Q8_0
    writer.add_quantization_version(2)
    writer.add_tokenizer_model("gpt2")
    writer.add_tokenizer_pre("smollm")
    writer.add_token_list([tok.id_to_token(i) for i in range(49152)])
    writer.add_token_types([3] * 17 + [1] * (49152 - 17))
    writer.add_token_merges(json.loads((src / "tokenizer.json").read_bytes())["model"]["merges"])
    writer.add_bos_token_id(1)
    writer.add_eos_token_id(2)
    writer.add_add_bos_token(False)
    names = gguf.get_tensor_name_map(gguf.MODEL_ARCH.LLAMA, 30)
    for key, tensor in load_file(src / "model.safetensors").items():
        name = names.get_name(key, try_suffixes=(".weight",))
        if not name:
            raise ValueError(f"Unexpected tensor {key}")
        x = tensor.float().numpy()
        if name.endswith(("attn_q.weight", "attn_k.weight")):
            # Interleave the two rotary halves inside each 64-dimensional head.
            x = x.reshape(-1, 2, 32, 576).swapaxes(1, 2).reshape(x.shape)
        if x.ndim == 2:
            qt = gguf.GGMLQuantizationType.Q8_0
            writer.add_tensor(name, gguf.quantize(x, qt), raw_dtype=qt)
        else:
            writer.add_tensor(name, x)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.model, args.output)
