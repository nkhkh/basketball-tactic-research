"""Small CPU interface checks; no model downloads or research weight updates."""
import unittest

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from src.models.language import MovementProjector, assemble_movement_prompt


class ToyTokenizer:
    eos_token_id = 1

    def apply_chat_template(self, messages, **kwargs):
        return "USER: " + messages[-1]["content"] + "\nASSISTANT: "

    def __call__(self, text, **kwargs):
        return {"input_ids": torch.tensor([[2 + ord(c) % 250 for c in text]], dtype=torch.long)}


class LanguageInterfaceTests(unittest.TestCase):
    def test_object_binding_answer_mask_and_gradient_path(self):
        torch.set_num_threads(2)
        config = Qwen3Config(vocab_size=256, hidden_size=32, intermediate_size=64,
                            num_hidden_layers=1, num_attention_heads=4,
                            num_key_value_heads=2, head_dim=8, max_position_embeddings=1024)
        model = Qwen3ForCausalLM(config).eval().requires_grad_(False)
        projector = MovementProjector(32, hidden_dim=16)
        features = torch.randn(1, 11, 96)
        projected = projector(features)
        projected.retain_grad()
        batch = assemble_movement_prompt(ToyTokenizer(), model, projected, "How did A1 move?", "Left.")
        prefix = batch.pop("prefix_length")
        answer_tokens = batch.pop("answer_tokens")
        positions = batch.pop("object_vector_positions")
        self.assertEqual(len(set(positions)), 11)
        torch.testing.assert_close(batch["inputs_embeds"][:, positions], projected, rtol=0, atol=0)
        self.assertTrue((batch["labels"][:, :prefix] == -100).all())
        self.assertEqual(int((batch["labels"] >= 0).sum()), answer_tokens)
        self.assertEqual(int(batch["labels"][0, -1]), ToyTokenizer.eos_token_id)
        weights = {k: p.clone() for k, p in model.state_dict().items()}
        loss = model(**batch, use_cache=False).loss
        loss.backward()
        self.assertTrue(all(p.grad is None and not p.requires_grad for p in model.parameters()))
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.norm() > 0
                            for p in projector.parameters()))
        self.assertTrue((projected.grad.norm(dim=-1) > 0).all())
        for key, value in model.state_dict().items():
            torch.testing.assert_close(value, weights[key], rtol=0, atol=0)
        with self.assertRaises(ValueError):
            projector(torch.randn(1, 10, 96))


if __name__ == "__main__":
    unittest.main()
