from __future__ import annotations

import inspect
import unittest

import torch
from diffusers import FlowMatchEulerDiscreteScheduler
from diffusers.pipelines.flux2.pipeline_flux2_klein import retrieve_timesteps

from pipeline.flux2_res_multistep import enable_flux2_res_multistep, use_flux2_sampler


def _reference_res_step(
    sample: torch.Tensor,
    velocity: torch.Tensor,
    sigmas: torch.Tensor,
    index: int,
    old_denoised: torch.Tensor | None,
    old_sigma_down: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    sigma = sigmas[index]
    sigma_next = sigmas[index + 1]
    denoised = sample - sigma * velocity
    if old_denoised is None or float(sigma_next) == 0.0:
        result = sample + velocity * (sigma_next - sigma)
    else:
        t = -torch.log(sigma)
        t_old = -torch.log(old_sigma_down)
        t_next = -torch.log(sigma_next)
        t_previous = -torch.log(sigmas[index - 1])
        h = t_next - t
        c2 = (t_previous - t_old) / h
        phi1 = torch.expm1(-h) / (-h)
        phi2 = (phi1 - 1.0) / (-h)
        b1 = torch.nan_to_num(phi1 - phi2 / c2, nan=0.0)
        b2 = torch.nan_to_num(phi2 / c2, nan=0.0)
        result = torch.exp(-h) * sample + h * (b1 * denoised + b2 * old_denoised)
    return result, denoised, sigma_next


class Flux2RESMultistepTests(unittest.TestCase):
    def _scheduler(self) -> FlowMatchEulerDiscreteScheduler:
        scheduler = FlowMatchEulerDiscreteScheduler(
            num_train_timesteps=1000,
            shift=1.0,
            use_dynamic_shifting=False,
        )
        return enable_flux2_res_multistep(scheduler)

    def test_matches_deterministic_comfy_res_multistep_equations(self) -> None:
        scheduler = self._scheduler()
        scheduler.set_timesteps(sigmas=[1.0, 0.72, 0.39, 0.14])
        scheduler.set_begin_index(0)
        sample = torch.tensor([[0.4, -0.7, 1.2]], dtype=torch.float32)
        reference = sample.clone()
        old_denoised = None
        old_sigma_down = None

        for index, timestep in enumerate(scheduler.timesteps):
            sigma = scheduler.sigmas[index]
            velocity = 0.17 * sample + 0.11 * sigma
            reference_velocity = 0.17 * reference + 0.11 * sigma
            sample = scheduler.step(velocity, timestep, sample, return_dict=False)[0]
            reference, old_denoised, old_sigma_down = _reference_res_step(
                reference,
                reference_velocity,
                scheduler.sigmas,
                index,
                old_denoised,
                old_sigma_down,
            )
            self.assertTrue(torch.allclose(sample, reference, atol=1e-6, rtol=1e-6))

    def test_resets_history_for_each_new_schedule(self) -> None:
        scheduler = self._scheduler()
        scheduler.set_timesteps(sigmas=[1.0, 0.5])
        first = torch.ones((1, 2), dtype=torch.float32)
        scheduler.step(torch.full_like(first, 0.25), scheduler.timesteps[0], first, return_dict=False)
        self.assertIsNotNone(scheduler._napkin_res_old_denoised)

        scheduler.set_timesteps(sigmas=[1.0, 0.25])

        self.assertIsNone(scheduler._napkin_res_old_denoised)
        self.assertIsNone(scheduler._napkin_res_old_sigma_down)

    def test_uses_one_model_prediction_per_step_and_differs_from_euler(self) -> None:
        res = self._scheduler()
        euler = FlowMatchEulerDiscreteScheduler(
            num_train_timesteps=1000,
            shift=1.0,
            use_dynamic_shifting=False,
        )
        sigmas = [1.0, 0.66, 0.31, 0.08]
        res.set_timesteps(sigmas=sigmas)
        euler.set_timesteps(sigmas=sigmas)
        res_sample = torch.tensor([[0.25, -0.4]], dtype=torch.float32)
        euler_sample = res_sample.clone()
        evaluations = 0

        for res_timestep, euler_timestep in zip(res.timesteps, euler.timesteps):
            res_velocity = res_sample.square() * 0.2 + 0.07
            euler_velocity = euler_sample.square() * 0.2 + 0.07
            evaluations += 1
            res_sample = res.step(res_velocity, res_timestep, res_sample, return_dict=False)[0]
            euler_sample = euler.step(euler_velocity, euler_timestep, euler_sample, return_dict=False)[0]

        self.assertEqual(evaluations, len(sigmas))
        self.assertFalse(torch.allclose(res_sample, euler_sample, atol=1e-7, rtol=1e-7))

    def test_can_switch_to_euler_and_back_without_replacing_scheduler(self) -> None:
        scheduler = self._scheduler()
        original_id = id(scheduler)

        self.assertEqual(use_flux2_sampler(scheduler, "flow_match_euler"), "flow_match_euler")
        self.assertIs(scheduler.step, scheduler._napkin_euler_step)
        self.assertEqual(use_flux2_sampler(scheduler, "res_multistep"), "res_multistep")

        self.assertEqual(id(scheduler), original_id)
        self.assertEqual(scheduler._napkin_sampler_name, "res_multistep")

    def test_preserves_custom_sigma_signature_required_by_flux2_pipeline(self) -> None:
        scheduler = enable_flux2_res_multistep(
            FlowMatchEulerDiscreteScheduler(
                num_train_timesteps=1000,
                use_dynamic_shifting=True,
            )
        )

        self.assertIn("sigmas", inspect.signature(scheduler.set_timesteps).parameters)
        timesteps, step_count = retrieve_timesteps(
            scheduler,
            device="cpu",
            sigmas=[1.0, 0.5],
            mu=1.2,
        )

        self.assertEqual(step_count, 2)
        self.assertEqual(len(timesteps), 2)
        self.assertEqual(len(scheduler.sigmas), 3)


if __name__ == "__main__":
    unittest.main()
