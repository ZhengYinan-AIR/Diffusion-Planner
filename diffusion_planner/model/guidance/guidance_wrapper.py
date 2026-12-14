from typing import List, Optional, Sequence
import torch

from diffusion_planner.model.diffusion_utils.sde import VPSDE_linear
from diffusion_planner.model.guidance.collision import collision_guidance_fn
from diffusion_planner.model.guidance.lateral_dynamics import lateral_dynamics_guidance_fn
from diffusion_planner.model.guidance.longitudinal_dynamics import longitudinal_dynamics_guidance_fn

N = 1
sde = VPSDE_linear()

GUIDANCE_REGISTRY = {
    "collision": collision_guidance_fn,
    "lateral": lateral_dynamics_guidance_fn,
    "longitudinal": longitudinal_dynamics_guidance_fn,
}


class GuidanceWrapper:
    def __init__(
        self,
        guidance_fns: Optional[Sequence[str]] = None,
        guidance_time_window: Optional[Sequence[float]] = None,
        lateral_scale: float = 1.0,
        longitudinal_scale: float = 1.0,
        a_lat_thresh: float = 0.0,
        j_lat_thresh: float = 0.0,
        a_up_thresh: float = 1.8,
        a_down_thresh: float = 3.4,
        j_lon_thresh: float = 3.0,
        grad_clip: float = 10.0,
    ):
        if guidance_fns is None:
            names = ["collision"]
        else:
            names = list(guidance_fns)

        self._guidance_names = names
        self._guidance_fns = []
        for name in names:
            if callable(name):
                self._guidance_fns.append(name)
            elif name in GUIDANCE_REGISTRY:
                self._guidance_fns.append(GUIDANCE_REGISTRY[name])
            else:
                raise ValueError(f"Unknown guidance function '{name}'. Available: {list(GUIDANCE_REGISTRY.keys())}")

        self._guidance_kwargs = {
            "lateral_scale": lateral_scale,
            "longitudinal_scale": longitudinal_scale,
            "a_lat_thresh": a_lat_thresh,
            "j_lat_thresh": j_lat_thresh,
            "a_up_thresh": a_up_thresh,
            "a_down_thresh": a_down_thresh,
            "j_lon_thresh": j_lon_thresh,
            "grad_clip": grad_clip,
        }
        # Only override guidance_time_window if explicitly configured (so default collision keeps [0.005, 0.1])
        if guidance_time_window is not None:
            self._guidance_kwargs["guidance_time_window"] = list(guidance_time_window)
        self._explicit_full_window = False

    def __call__(self, x_in, t_input, cond, *args, **kwargs):
        """
        This function is a wrapper for the guidance functions in the model.
        """
        B, P, _ = x_in.shape
        if len(self._guidance_fns) == 0:
            return torch.zeros(B, device=x_in.device, dtype=x_in.dtype)

        energy = 0

        state_normalizer = kwargs["state_normalizer"]
        observation_normalizer = kwargs["observation_normalizer"]

        model = kwargs["model"]
        model_condition = kwargs["model_condition"]

        x_fix = model(x_in, t_input, **model_condition).detach() - x_in.detach()
        x_fix = x_fix.reshape(B, P, -1, 4)
        x_fix[:, :, 0] = 0.0
        x_in = x_in + x_fix.reshape(B, P, -1)

        x_in = state_normalizer.inverse(x_in.reshape(B, P, -1, 4))
        # Avoid mutating caller's inputs dict in place across guidance calls
        call_kwargs = dict(kwargs)
        call_kwargs["inputs"] = observation_normalizer.inverse(kwargs["inputs"])
        call_kwargs.update(self._guidance_kwargs)

        for guidance_fn in self._guidance_fns:
            energy = energy + guidance_fn(x_in, t_input, cond, **call_kwargs)

        assert not torch.isnan(energy).any(), "Guidance energy contains NaN!"

        return energy
