"""Check the actual HF learning-rate schedule and checkpoint rotation used by the main SFT run."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
import yaml
from transformers import TrainerControl, get_scheduler
from transformers.trainer_utils import rotate_checkpoints

from competition.gemma12b.sft_thinking import CooldownCheckpoints


class MainSchedule(unittest.TestCase):
    def test_schedule_and_completed_checkpoint_rotation(self):
        config = yaml.safe_load(Path(__file__).with_name("sft-main.yaml").read_text())
        args = SimpleNamespace(**config)
        opt = torch.optim.AdamW([torch.nn.Parameter(torch.ones(1))], lr=args.learning_rate)
        scheduler = get_scheduler(
            args.lr_scheduler_type,
            opt,
            args.warmup_steps,
            args.max_steps,
            scheduler_specific_kwargs=args.lr_scheduler_kwargs,
        )
        callback = CooldownCheckpoints()
        history = [scheduler.get_last_lr()[0]]
        steps = []
        with tempfile.TemporaryDirectory() as output:
            for step in range(1, args.max_steps + 1):
                opt.step()
                scheduler.step()
                history.append(scheduler.get_last_lr()[0])
                state = SimpleNamespace(global_step=step, max_steps=args.max_steps)
                control = TrainerControl(should_save=step % args.save_steps == 0 or step == args.max_steps)
                if callback.on_step_end(args, state, control).should_save:
                    steps.append(step)
                    (Path(output) / f"checkpoint-{step}").mkdir()
                    rotate_checkpoints(output, args.save_total_limit)
                    retained = sorted(int(p.name.split("-")[1]) for p in Path(output).iterdir())
                    self.assertEqual(retained, [step] if step < 125 else [112, 125])
        self.assertEqual(steps, [32, 64, 96, 112, 125])
        self.assertEqual(history[0], 0.0)
        self.assertEqual(history[5:113], [args.learning_rate] * 108)
        for offset in range(14):
            self.assertAlmostEqual(history[112 + offset], args.learning_rate * (13 - offset) / 13, places=13)
