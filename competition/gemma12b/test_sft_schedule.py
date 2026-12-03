"""Check the three-epoch Gemma learning-rate schedule and checkpoint payload policy."""

import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
import yaml
from transformers import TrainerControl, get_scheduler

from competition.gemma12b.sft_thinking import CooldownCheckpoints


class MainSchedule(unittest.TestCase):
    def test_schedule_and_checkpoint_contents(self):
        args = SimpleNamespace(**yaml.safe_load(Path(__file__).with_name("sft-main.yaml").read_text()))
        opt = torch.optim.AdamW([torch.nn.Parameter(torch.ones(1))], lr=args.learning_rate)
        sched = get_scheduler(
            args.lr_scheduler_type,
            opt,
            args.warmup_steps,
            args.max_steps,
            scheduler_specific_kwargs=args.lr_scheduler_kwargs,
        )
        callback = CooldownCheckpoints()
        history = [sched.get_last_lr()[0]]
        saves = {}
        for step in range(1, args.max_steps + 1):
            opt.step()
            sched.step()
            history.append(sched.get_last_lr()[0])
            state = SimpleNamespace(global_step=step, max_steps=args.max_steps)
            control = callback.on_step_end(args, state, TrainerControl())
            if control.should_save:
                saves[step] = args.save_only_model
        self.assertEqual(saves, {200: True, 400: True, 540: False, 600: False})
        self.assertGreaterEqual(args.save_total_limit, len(saves))
        self.assertEqual(args.num_train_epochs * 6400, 32 * args.max_steps)
        for step in range(21):
            self.assertAlmostEqual(history[step], args.learning_rate * step / 20, places=13)
        self.assertEqual(history[20:541], [args.learning_rate] * 521)
        for offset in range(61):
            self.assertAlmostEqual(history[540 + offset], args.learning_rate * (60 - offset) / 60, places=13)
