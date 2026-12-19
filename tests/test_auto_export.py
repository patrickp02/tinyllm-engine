"""Architecture detection must fail closed before creating an incompatible Pi binary."""
import unittest
from pathlib import Path

import torch

if (Path(__file__).resolve().parents[1] / "native").is_dir():
    from native.auto_export import chat_text, hadamard, profile
else:
    from export import chat_text, hadamard, profile


SMOL = dict(model_type="llama", hidden_size=960, intermediate_size=2560, num_hidden_layers=32,
            num_attention_heads=15, num_key_value_heads=5, hidden_act="silu", vocab_size=49152,
            tie_word_embeddings=True, rms_norm_eps=1e-5, bos_token_id=1, eos_token_id=2,
            max_position_embeddings=8192, rope_theta=100000)
QWEN = SMOL | dict(model_type="qwen3", hidden_size=1024, intermediate_size=3072, num_hidden_layers=28,
                   num_attention_heads=16, num_key_value_heads=8, head_dim=128, vocab_size=151936,
                   rms_norm_eps=1e-6, bos_token_id=151643, eos_token_id=151645,
                   max_position_embeddings=40960, rope_theta=1000000)


class ModelProfiles(unittest.TestCase):
    def test_shapes(self):
        p, _, chat = profile(SMOL)
        self.assertTrue(chat)
        self.assertEqual((p.magic, p.heads*p.head, p.kv_heads*p.head), (b"SMOLPI02", 960, 320))
        p, _, chat = profile(QWEN)
        self.assertTrue(chat)
        self.assertEqual((p.magic, p.dim, p.heads*p.head, p.kv_heads*p.head), (b"QWENPI01", 1024, 2048, 1024))
        old = SMOL | dict(hidden_size=576, intermediate_size=1536, num_hidden_layers=30,
                          num_attention_heads=9, num_key_value_heads=3, bos_token_id=0, eos_token_id=0)
        p, _, chat = profile(old)
        self.assertFalse(chat)
        self.assertEqual(p.magic, b"SMOLPI01")

    def test_reject_unsupported_variants(self):
        for change in (dict(head_dim=64), dict(num_hidden_layers=32), dict(rms_norm_eps=1e-5),
                       dict(eos_token_id=2), dict(attention_bias=True), dict(tie_word_embeddings=False),
                       dict(sliding_window=4096), dict(rope_scaling={"factor": 2}), dict(model_type="qwen2")):
            with self.subTest(change=change), self.assertRaises(ValueError):
                profile(QWEN | change)
        with self.assertRaises(ValueError):
            profile(SMOL | {"num_key_value_heads": 3})

    def test_non_thinking_chat(self):
        text = "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n"
        self.assertEqual(chat_text("Hi"), text)
        self.assertEqual(chat_text("Hi", qwen=True), text+"<think>\n\n</think>\n\n")

    def test_rotation(self):
        for channels in (960, 1024, 2048, 2560, 3072):
            x = torch.randn(3, channels, dtype=torch.float64)
            torch.testing.assert_close(hadamard(hadamard(x)), x)


if __name__ == "__main__":
    unittest.main()
