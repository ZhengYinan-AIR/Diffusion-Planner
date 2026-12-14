import torch
from diffusion_planner.model.guidance.lateral_dynamics import (
    _gaussian_smooth_1d,
    _time_window_mask,
)


def longitudinal_dynamics_guidance_fn(x, t, cond, inputs, *args, **kwargs) -> torch.Tensor:
    """
    Longitudinal comfort classifier guidance for ego trajectory.

    Applies asymmetric thresholded longitudinal acceleration penalty (leaving margin
    inside nuPlan comfort bounds [2.40, -4.05] m/s^2) plus longitudinal jerk penalty,
    smoothed via 1D Gaussian linear surrogate gradient.

    Args:
        x: [B, P, T + 1, 4] denormalized trajectory in ego frame (x, y, cos, sin).
        t: [B] or [B, 1] continuous diffusion time.
    Returns:
        energy: [B] scalar guidance energy per batch item.
    """
    B, P, _, _ = x.shape
    x = x.reshape(B, P, -1, 4)

    time_window = kwargs.get("guidance_time_window", [0.0, 0.08])
    longitudinal_scale = float(kwargs.get("longitudinal_scale", 1.0))
    dt = float(kwargs.get("dt", 0.1))
    a_up_thresh = float(kwargs.get("a_up_thresh", 1.8))
    a_down_thresh = float(kwargs.get("a_down_thresh", 3.4))
    lambda_j = float(kwargs.get("lambda_j_lon", 0.5))
    j_lon_thresh = float(kwargs.get("j_lon_thresh", 3.0))
    sigma = float(kwargs.get("smooth_sigma", 1.5))
    radius = int(kwargs.get("smooth_radius", 4))
    grad_clip = float(kwargs.get("grad_clip", 10.0))

    mask_t = _time_window_mask(t, time_window)
    x_active = torch.where(mask_t, x, x.detach())

    x_lon = x_active[:, 0, 1:, 0]  # [B, T]
    v_x = (x_lon[:, 1:] - x_lon[:, :-1]) / dt
    a_x = (v_x[:, 1:] - v_x[:, :-1]) / dt
    j_x = (a_x[:, 1:] - a_x[:, :-1]) / dt

    a_up_excess = torch.clamp(a_x - a_up_thresh, min=0.0)
    a_down_excess = torch.clamp(-a_x - a_down_thresh, min=0.0)
    j_excess = torch.clamp(j_x.abs() - j_lon_thresh, min=0.0) if j_lon_thresh > 0.0 else j_x

    cost = (a_up_excess ** 2 + a_down_excess ** 2).mean(dim=-1) + lambda_j * (j_excess ** 2).mean(dim=-1)

    grad_x = torch.autograd.grad(cost.sum(), x_lon, retain_graph=True, allow_unused=True)[0]
    if grad_x is None:
        return torch.zeros(B, device=x.device, dtype=x.dtype)

    grad_s = _gaussian_smooth_1d(grad_x.detach(), sigma=sigma, radius=radius)
    if grad_clip > 0.0:
        grad_s = torch.clamp(grad_s, min=-grad_clip, max=grad_clip)

    energy = -(longitudinal_scale * torch.sum(grad_s * x_lon, dim=-1))  # [B]
    return energy
