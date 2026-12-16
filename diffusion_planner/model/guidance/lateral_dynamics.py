import torch
import torch.nn.functional as F


def _gaussian_smooth_1d(grad: torch.Tensor, sigma: float = 1.5, radius: int = 4) -> torch.Tensor:
    """
    Smooth a [B, T] gradient tensor along the time dimension using a normalized 1D Gaussian kernel.
    """
    kernel_size = 2 * radius + 1
    coords = torch.arange(-radius, radius + 1, dtype=grad.dtype, device=grad.device)
    kernel = torch.exp(-0.5 * (coords / sigma) ** 2)
    kernel = kernel / (kernel.sum() + 1e-8)
    kernel = kernel.view(1, 1, kernel_size)

    padded = F.pad(grad.unsqueeze(1), (radius, radius), mode="replicate")
    smoothed = F.conv1d(padded, kernel).squeeze(1)
    return smoothed


def _time_window_mask(t: torch.Tensor, time_window) -> torch.Tensor:
    """
    Build a broadcastable boolean mask [B, 1, 1, 1] for continuous diffusion time t.
    time_window=None means full window (always active).
    """
    t_flat = t.reshape(-1)
    if time_window is None:
        mask = torch.ones_like(t_flat, dtype=torch.bool)
    else:
        t_min, t_max = float(time_window[0]), float(time_window[1])
        mask = (t_flat >= t_min) & (t_flat <= t_max)
    return mask.view(-1, 1, 1, 1)


def lateral_dynamics_guidance_fn(x, t, cond, inputs, *args, **kwargs) -> torch.Tensor:
    """
    Lateral dynamics classifier guidance for ego trajectory.

    Computes lateral acceleration (a_y) and lateral jerk (j_y) penalties in ego frame,
    smooths d(cost)/dy along time with a 1D Gaussian filter, and returns the linear
    surrogate energy -(lateral_scale * sum(grad_s.detach() * y)) to suppress high-frequency
    Jacobian amplification inside GuidanceWrapper.

    Args:
        x: [B, P, T + 1, 4] denormalized trajectory in ego frame (x, y, cos, sin).
        t: [B] or [B, 1] continuous diffusion time.
    Returns:
        energy: [B] scalar guidance energy per batch item.
    """
    B, P, _, _ = x.shape
    x = x.reshape(B, P, -1, 4)

    time_window = kwargs.get("guidance_time_window", [0.0, 0.08])
    lateral_scale = float(kwargs.get("lateral_scale", 1.0))
    dt = float(kwargs.get("dt", 0.1))
    lambda_j = float(kwargs.get("lambda_j", 2.0))
    a_lat_thresh = float(kwargs.get("a_lat_thresh", 0.0))
    j_lat_thresh = float(kwargs.get("j_lat_thresh", 0.0))
    sigma = float(kwargs.get("smooth_sigma", 1.5))
    radius = int(kwargs.get("smooth_radius", 4))
    grad_clip = float(kwargs.get("grad_clip", 10.0))

    mask_t = _time_window_mask(t, time_window)
    x_active = torch.where(mask_t, x, x.detach())

    # Only guide ego future trajectory; detach neighbors
    y = x_active[:, 0, 1:, 1]  # [B, T]
    v_y = (y[:, 1:] - y[:, :-1]) / dt
    a_y = (v_y[:, 1:] - v_y[:, :-1]) / dt
    j_y = (a_y[:, 1:] - a_y[:, :-1]) / dt

    if a_lat_thresh > 0.0:
        a_pen = torch.clamp(a_y.abs() - a_lat_thresh, min=0.0)
    else:
        a_pen = a_y

    if j_lat_thresh > 0.0:
        j_pen = torch.clamp(j_y.abs() - j_lat_thresh, min=0.0)
    else:
        j_pen = j_y

    cost = (a_pen ** 2).mean(dim=-1) + lambda_j * (j_pen ** 2).mean(dim=-1)  # [B]

    grad_y = torch.autograd.grad(cost.sum(), y, retain_graph=True, allow_unused=True)[0]
    if grad_y is None:
        return torch.zeros(B, device=x.device, dtype=x.dtype)

    grad_s = _gaussian_smooth_1d(grad_y.detach(), sigma=sigma, radius=radius)
    if grad_clip > 0.0:
        grad_s = torch.clamp(grad_s, min=-grad_clip, max=grad_clip)

    energy = -(lateral_scale * torch.sum(grad_s * y, dim=-1))  # [B]
    return energy
