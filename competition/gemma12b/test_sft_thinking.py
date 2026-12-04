"""CPU regression checks for the pinned local Gemma processor, generated-token masks and export template."""

import hashlib
import tempfile
import unittest
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoConfig, AutoProcessor, GenerationConfig

from competition.gemma12b.sft_targets import SelectedTargetCollator, bake_targets
from competition.gemma12b.sft_thinking import TEMPLATE_SHA256, target_collator, training_processor
from halo.data.pipeline.vlm_rows import build_vlm_row_processor


class ThinkingTargets(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        snapshot = Path(__file__).resolve().parents[2] / "private_record/models/gemma-4-12B-it"
        if not snapshot.is_dir():
            raise unittest.SkipTest("Download the pinned competition Gemma processor to run this CPU check.")
        cls.original = AutoProcessor.from_pretrained(snapshot, local_files_only=True)
        cls.renderer = training_processor(cls.original)
        cls.tok = cls.original.tokenizer
        cls.native = target_collator(
            cls.renderer,
            cls.tok,
            262_144,
            AutoConfig.from_pretrained(snapshot, local_files_only=True),
            GenerationConfig.from_pretrained(snapshot, local_files_only=True),
        )
        cls.row = staticmethod(build_vlm_row_processor("messages", images_field="images"))

    def example(self, messages, targets, image=False):
        row = self.row({"messages": messages, "images": [Image.new("RGB", (64, 64))] if image else []})
        row["supervised_assistant_turns"] = targets
        return {**row, **bake_targets(row, native=self.native)}

    def test_parallel_tools_and_image(self):
        calls = [
            {"id": name, "type": "function", "function": {"name": name, "arguments": {}}} for name in ("one", "two")
        ]
        messages = [
            {"role": "user", "content": "Read both."},
            {
                "role": "assistant",
                "tool_calls": calls,
                "content": "<think>check both</think>",
                "reasoning": "check both",
            },
            *[{"role": "tool", "tool_call_id": name, "content": "hidden observation"} for name in ("one", "two")],
            {"role": "assistant", "content": "<think>old reason</think>OK"},
            {"role": "user", "content": "Then?"},
            {"role": "assistant", "thinking": "new reason", "content": "Yes"},
        ]
        batch = SelectedTargetCollator(self.native)(
            [self.example(messages, [0], image=True), self.example(messages, [1]), self.example(messages, [2])]
        )
        texts = [self.tok.decode(row[row != -100].tolist()) for row in batch["labels"]]
        self.assertEqual(
            texts[0],
            "<|channel>thought\ncheck both\n<channel|><|tool_call>call:one{}<tool_call|><|tool_call>call:two{}<tool_call|><|tool_response>",
        )
        self.assertEqual(texts[1], "old reason\n<channel|>OK<turn|>")
        self.assertEqual(texts[2], "<|channel>thought\nnew reason\n<channel|>Yes<turn|>")
        self.assertIn("image_position_ids", batch)
        messages[4] = {"role": "assistant", "content": "OK"}
        b = SelectedTargetCollator(self.native)([self.example(messages, [1])])
        self.assertEqual(self.tok.decode(b["labels"][0][b["labels"][0] != -100].tolist()), "<channel|>OK<turn|>")

    def test_gathered_projection_predicts_the_same_tokens(self):
        messages = [
            {"role": "user", "content": "Count."},
            {"role": "assistant", "reasoning": "Count both objects.", "content": "Two."},
            {"role": "user", "content": "Then add one."},
            {"role": "assistant", "content": "Three."},
        ]
        row = self.example(messages, None)
        full = SelectedTargetCollator(self.native)([row])
        gathered = SelectedTargetCollator(self.native, project_targets_only=True)([row])
        self.assertTrue(torch.equal(full["input_ids"], gathered["input_ids"]))
        states = torch.randn(full["input_ids"].shape[1], 8, generator=torch.Generator().manual_seed(42))
        head = torch.nn.Linear(8, 64, bias=False)

        def loss(hidden, labels):
            labels = torch.where(labels == -100, -100, labels % 64)
            return torch.nn.functional.cross_entropy(head(hidden)[:-1], labels[0, 1:])

        dense_loss = loss(states, full["labels"])
        target_loss = loss(states[gathered["logits_to_keep"]], gathered["labels"])
        torch.testing.assert_close(dense_loss, target_loss)
        torch.testing.assert_close(
            torch.autograd.grad(dense_loss, head.weight)[0], torch.autograd.grad(target_loss, head.weight)[0]
        )

    def test_terminal_prefix_uses_stock_history_and_generates_mixed_tool_reply(self):
        call = {"type": "function", "id": "c1", "function": {"name": "read", "arguments": {"path": "one"}}}
        history = [
            {"role": "user", "content": "Read both files."},
            {"role": "assistant", "content": "Checking file one.", "tool_calls": [call]},
            {"role": "tool", "name": "read", "tool_call_id": "c1", "content": "First result"},
        ]
        target = {
            "role": "assistant",
            "content": "Opening file two.",
            "reasoning": "Read the other one.",
            "tool_calls": [{**call, "id": "c2"}],
            "halo_native_target": True,
        }
        row = self.example([*history, target], [1])
        batch = SelectedTargetCollator(self.native)([row])
        prefix = self.original.apply_chat_template(
            history, enable_thinking=True, tokenize=False, add_generation_prompt=True
        )
        prefix_ids = self.tok.encode(prefix, add_special_tokens=False)
        scored = (batch["labels"][0] != -100).nonzero().flatten()
        self.assertEqual(scored[0].item(), len(prefix_ids))
        self.assertEqual(batch["input_ids"][0, : len(prefix_ids)].tolist(), prefix_ids)
        answer = self.tok.decode(batch["labels"][0, scored].tolist())
        self.assertTrue(answer.startswith("Read the other one.\n<channel|>Opening file two.<|tool_call>"))
        self.assertTrue(answer.endswith("<tool_call|><|tool_response>"))

    def test_response_limit_and_export(self):
        prompt = [{"role": "user", "content": "Count"}]
        for length in (32768, 32769):
            row = prompt + [{"role": "assistant", "content": " ".join(["X"] * (length - 1))}]
            if length == 32769:
                with self.assertRaisesRegex(ValueError, "32769 response tokens"):
                    self.example(row, None)
            else:
                batch = SelectedTargetCollator(self.native)([self.example(row, None)])
                self.assertEqual(int((batch["labels"] != -100).sum()), length)
        with tempfile.TemporaryDirectory() as output:
            self.original.save_pretrained(output)
            self.assertEqual(
                hashlib.sha256((Path(output) / "chat_template.jinja").read_bytes()).hexdigest(), TEMPLATE_SHA256
            )


if __name__ == "__main__":
    unittest.main()
