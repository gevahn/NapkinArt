from __future__ import annotations

from types import MethodType
from typing import Any


RES_MULTISTEP_SAMPLER_NAME = "res_multistep"
FLOW_MATCH_EULER_SAMPLER_NAME = "flow_match_euler"


def _reset_res_history(scheduler: object) -> None:
    scheduler._napkin_res_old_denoised = None
    scheduler._napkin_res_old_sigma_down = None


def _set_timesteps_with_res_reset(
    self: object,
    num_inference_steps: int | None = None,
    device: object | None = None,
    sigmas: list[float] | None = None,
    mu: float | None = None,
    timesteps: list[float] | None = None,
) -> object:
    # Keep the explicit Diffusers signature: Flux2KleinPipeline uses
    # inspect.signature() to decide whether custom sigma schedules are valid.
    result = self._napkin_euler_set_timesteps(
        num_inference_steps=num_inference_steps,
        device=device,
        sigmas=sigmas,
        mu=mu,
        timesteps=timesteps,
    )
    _reset_res_history(self)
    return result


def _set_begin_index_with_res_reset(self: object, *args: object, **kwargs: object) -> object:
    result = self._napkin_euler_set_begin_index(*args, **kwargs)
    _reset_res_history(self)
    return result


def _res_multistep_step(
    self: object,
    model_output: object,
    timestep: object,
    sample: object,
    s_churn: float = 0.0,
    s_tmin: float = 0.0,
    s_tmax: float = float("inf"),
    s_noise: float = 1.0,
    generator: object | None = None,
    per_token_timesteps: object | None = None,
    return_dict: bool = True,
) -> object:
    """Apply ComfyUI's deterministic RES multistep update to a flow prediction."""
    import torch

    if per_token_timesteps is not None or bool(getattr(self.config, "stochastic_sampling", False)):
        _reset_res_history(self)
        return self._napkin_euler_step(
            model_output,
            timestep,
            sample,
            s_churn=s_churn,
            s_tmin=s_tmin,
            s_tmax=s_tmax,
            s_noise=s_noise,
            generator=generator,
            per_token_timesteps=per_token_timesteps,
            return_dict=return_dict,
        )

    if isinstance(timestep, int) or (
        isinstance(timestep, torch.Tensor) and timestep.dtype in {torch.int32, torch.int64}
    ):
        raise ValueError(
            "Passing integer indices to the FLUX.2 RES multistep scheduler is unsupported; "
            "pass a value from scheduler.timesteps."
        )
    if self.step_index is None:
        self._init_step_index(timestep)

    sigma_index = int(self.step_index)
    sigma = self.sigmas[sigma_index].to(device=sample.device, dtype=torch.float32)
    sigma_next = self.sigmas[sigma_index + 1].to(device=sample.device, dtype=torch.float32)
    sample_f32 = sample.to(torch.float32)
    velocity_f32 = model_output.to(device=sample.device, dtype=torch.float32)
    denoised = sample_f32 - sigma * velocity_f32
    old_denoised = self._napkin_res_old_denoised

    # RES uses Euler to establish its history and to land exactly at sigma zero.
    terminal_step = sigma_index + 1 == len(self.sigmas) - 1
    if old_denoised is None or terminal_step:
        result = self._napkin_euler_step(
            model_output,
            timestep,
            sample,
            s_churn=s_churn,
            s_tmin=s_tmin,
            s_tmax=s_tmax,
            s_noise=s_noise,
            generator=generator,
            per_token_timesteps=None,
            return_dict=return_dict,
        )
    else:
        sigma_previous = self.sigmas[sigma_index - 1].to(device=sample.device, dtype=torch.float32)
        old_sigma_down = self._napkin_res_old_sigma_down.to(device=sample.device, dtype=torch.float32)
        t = -torch.log(sigma)
        t_old = -torch.log(old_sigma_down)
        t_next = -torch.log(sigma_next)
        t_previous = -torch.log(sigma_previous)
        h = t_next - t
        c2 = (t_previous - t_old) / h

        phi1 = torch.expm1(-h) / (-h)
        phi2 = (phi1 - 1.0) / (-h)
        b1 = torch.nan_to_num(phi1 - phi2 / c2, nan=0.0)
        b2 = torch.nan_to_num(phi2 / c2, nan=0.0)
        previous_sample = torch.exp(-h) * sample_f32 + h * (b1 * denoised + b2 * old_denoised)
        previous_sample = previous_sample.to(model_output.dtype)
        self._step_index += 1

        if return_dict:
            from diffusers.schedulers.scheduling_flow_match_euler_discrete import (
                FlowMatchEulerDiscreteSchedulerOutput,
            )

            result = FlowMatchEulerDiscreteSchedulerOutput(prev_sample=previous_sample)
        else:
            result = (previous_sample,)

    self._napkin_res_old_denoised = denoised.detach()
    self._napkin_res_old_sigma_down = sigma_next.detach()
    return result


def enable_flux2_res_multistep(scheduler: Any) -> Any:
    """Turn a Diffusers FlowMatch Euler instance into deterministic RES multistep in place."""
    if getattr(scheduler, "_napkin_sampler_name", "") == RES_MULTISTEP_SAMPLER_NAME:
        return scheduler
    required = ("step", "set_timesteps", "set_begin_index", "_init_step_index")
    if not all(callable(getattr(scheduler, name, None)) for name in required):
        return scheduler

    scheduler._napkin_euler_step = scheduler.step
    scheduler._napkin_euler_set_timesteps = scheduler.set_timesteps
    scheduler._napkin_euler_set_begin_index = scheduler.set_begin_index
    scheduler.step = MethodType(_res_multistep_step, scheduler)
    scheduler.set_timesteps = MethodType(_set_timesteps_with_res_reset, scheduler)
    scheduler.set_begin_index = MethodType(_set_begin_index_with_res_reset, scheduler)
    scheduler._napkin_sampler_name = RES_MULTISTEP_SAMPLER_NAME
    _reset_res_history(scheduler)
    return scheduler


def use_flux2_sampler(scheduler: Any, sampler_name: str) -> str:
    """Select RES or restore the original Euler methods without replacing model components."""
    normalized = str(sampler_name or "").strip().lower()
    if normalized != FLOW_MATCH_EULER_SAMPLER_NAME:
        enable_flux2_res_multistep(scheduler)
        return RES_MULTISTEP_SAMPLER_NAME

    if getattr(scheduler, "_napkin_sampler_name", "") == RES_MULTISTEP_SAMPLER_NAME:
        scheduler.step = scheduler._napkin_euler_step
        scheduler.set_timesteps = scheduler._napkin_euler_set_timesteps
        scheduler.set_begin_index = scheduler._napkin_euler_set_begin_index
        _reset_res_history(scheduler)
    scheduler._napkin_sampler_name = FLOW_MATCH_EULER_SAMPLER_NAME
    return FLOW_MATCH_EULER_SAMPLER_NAME
