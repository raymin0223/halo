"""Compare the minimized GRPO loss's custom backward with a dense OPRD projection."""

import unittest

import torch

from competition.gemma12b.mixed_rl.oprd import guided_logits, student_support


class ProjectionTests(unittest.TestCase):
    def test_duplicate_and_absent_actions_follow_the_signed_dense_oracle(self):
        student = torch.tensor([[4.0, 2, 1, 0]] * 3, requires_grad=True)
        actions = torch.tensor([0, 3, 1])
        ids = student_support(student, actions, topk=2)
        self.assertEqual(ids.tolist(), [[0, 0, 1], [3, 0, 1], [1, 0, 1]])
        teacher = torch.tensor([[4.0, 2, 1, 0]] * 3, requires_grad=True)
        ref = torch.full_like(teacher, 3.0, requires_grad=True)
        raw_gradient = torch.tensor([[-1.0, 1, 0, 0], [1.0, 0, 0, -1], [0.0, 0, 0, 0]])
        guided = guided_logits(
            student, teacher.gather(-1, ids), ref.gather(-1, ids), ids, strength=2, negative_scale=0.5
        )
        torch.testing.assert_close(guided, student.detach(), rtol=0, atol=0)
        (guided * raw_gradient).sum().backward()
        expected = raw_gradient.clone()
        for i, coordinates in enumerate(([0, 1], [0, 1, 3], [0, 1])):
            d = torch.zeros(4)
            shift = (teacher.detach() - ref.detach())[i, coordinates]
            d[coordinates] = torch.nn.functional.normalize(shift - shift.mean(), dim=0)
            alpha = raw_gradient[i] @ d
            expected[i] += (2 if alpha < 0 else 0.5) * alpha * d
        torch.testing.assert_close(student.grad, expected)
        self.assertIsNone(teacher.grad)
        self.assertIsNone(ref.grad)

    def test_constant_shift_and_clipped_tokens_preserve_baseline(self):
        z = torch.tensor([[0.5, 1.0, 2.0]] * 3, requires_grad=True)
        action = torch.tensor([0, 1, 2])
        ids = student_support(z, action)
        reference = torch.zeros_like(z)
        teacher = torch.tensor([[3.0, 3, 3], [0.0, 2, -1], [0.0, -1, 3]])
        logits = guided_logits(
            z, teacher.gather(-1, ids), reference.gather(-1, ids), ids, strength=1, negative_scale=0.5
        )
        old_logps = z.detach().log_softmax(-1).gather(-1, action[:, None]).squeeze(-1)
        old_logps = old_logps - torch.tensor([0.0, 1.0, -1.0])
        advantages = torch.tensor([1.0, 1.0, -1.0])

        def objective(x):
            logps = x.log_softmax(-1).gather(-1, action[:, None]).squeeze(-1)
            ratio = (logps - old_logps).exp()
            return -torch.minimum(ratio * advantages, ratio.clamp(0.8, 1.28) * advantages).sum()

        actual = torch.autograd.grad(objective(logits), z)[0]
        baseline = torch.autograd.grad(objective(z), z)[0]
        torch.testing.assert_close(actual, baseline, rtol=0, atol=0)
        self.assertEqual(actual[1:].count_nonzero(), 0)
        with self.assertRaises(ValueError):
            guided_logits(z, teacher, reference, ids, strength=-0.5, negative_scale=0.0)

    def test_reverse_kl_projection_matches_autograd_on_unique_support(self):
        student = torch.tensor([[2.0, 1.0, -1.0, -2.0]] * 3, requires_grad=True)
        teacher = torch.tensor([[1.0, 3.0, 0.0, -3.0]] * 2 + [[6.0, 5.0, 3.0, 2.0]], requires_grad=True)
        reference = student.detach().requires_grad_()
        ids = student_support(student, torch.tensor([0, 3, 2]), topk=3)
        self.assertEqual(ids.tolist(), [[0, 0, 1, 2], [3, 0, 1, 2], [2, 0, 1, 2]])
        incoming = torch.tensor([[1.0, -1.0, 0.5, 0.25], [-1.0, 1.0, -0.5, 0.5], [1.0, -2.0, 3.0, -4.0]])
        logits = guided_logits(
            student,
            teacher.gather(-1, ids),
            reference.gather(-1, ids),
            ids,
            strength=0.5,
            negative_scale=0.2,
            guidance_direction="reverse-kl",
        )
        torch.testing.assert_close(logits, student.detach(), rtol=0, atol=0)
        (logits * incoming).sum().backward()

        expected = incoming.clone()
        for row, (coordinates, strength) in enumerate((([0, 1, 2], 0.5), ([0, 1, 2, 3], 0.2))):
            student_support_logits = student.detach()[row, coordinates].double().requires_grad_()
            log_p = student_support_logits.log_softmax(dim=-1)
            log_q = teacher.detach()[row, coordinates].double().log_softmax(dim=-1)
            kl = (log_p.exp() * (log_p - log_q)).sum()
            (grad,) = torch.autograd.grad(kl, student_support_logits)
            direction = torch.nn.functional.normalize(-grad, dim=0).float()
            alignment = incoming[row, coordinates] @ direction
            self.assertEqual(alignment < 0, row == 0)
            expected[row, coordinates] += strength * alignment * direction

        torch.testing.assert_close(student.grad, expected)
        torch.testing.assert_close(student.grad[2], incoming[2], rtol=0, atol=0)
        self.assertIsNone(teacher.grad)
        self.assertIsNone(reference.grad)
