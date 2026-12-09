"""
Consistency Flow Matching (CFM) Distillation Loss.

Theoretical Grounding:
- Luo et al., "Latent Consistency Models: Synthesizing High-Resolution Images with Few-Step Inference", Springer ECCV 2024.
- Song et al., "Consistency Models", ICML 2023.
- Song & Dhariwal, "Improved Techniques for Training Consistency Models", ICLR 2024.
- Liu et al., "Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow", ICLR 2023.
- Lipman et al., "Flow Matching for Generative Modeling", ICLR 2023.

Formulation:
A teacher flow-matching model predicts velocity field v_phi(x_t, t, c) along ODE dx/dt = v_phi(x_t, t).
The student consistency network f_theta(x_t, t, c) directly estimates the clean trajectory origin x_0:
    f_theta(x_t, t, c) = c_skip(t) * x_t + c_out(t) * F_theta(x_t, t, c)
Boundary condition: c_skip(0) = 1.0, c_out(0) = 0.0 ensuring f_theta(x_0, 0, c) == x_0.
Teacher rollout from t_{n+1} to t_n:
    x_hat_{t_n} = x_{t_{n+1}} + (t_n - t_{n+1}) * v_phi(x_{t_{n+1}}, t_{n+1}, c)
Self-Consistency Distillation Loss:
    L_CD(theta) = PseudoHuber(f_theta(x_{t_{n+1}}, t_{n+1}, c), f_{theta^-}(x_hat_{t_n}, t_n, c))
where theta^- denotes the Exponential Moving Average (EMA) student parameters.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch

from .dora_sota import _normalize_spatial_mask_4d


@dataclass
class CFMLossOutput:
    loss: torch.Tensor
    consistency_term: torch.Tensor
    pseudo_huber_term: torch.Tensor
    student_pred: torch.Tensor
    target_pred: torch.Tensor


def pseudo_huber_loss(
    pred: torch.Tensor, target: torch.Tensor, c: float = 0.001, reduction: str = "mean"
) -> torch.Tensor:
    """Computes the Pseudo-Huber loss d(x, y) = sqrt(||x - y||^2 + c^2) - c.
    Song & Dhariwal (ICLR 2024) prove this metric eliminates gradient spikes at high noise
    while preserving sub-pixel visual sharpness for few-step generative distillation.
    """
    diff_sq = (pred - target) ** 2
    # Spatial sum / mean per sample
    if diff_sq.ndim > 1:
        dim_list = list(range(1, diff_sq.ndim))
        per_sample_sq = diff_sq.mean(dim=dim_list)
    else:
        per_sample_sq = diff_sq

    huber = torch.sqrt(per_sample_sq + (c ** 2)) - c
    if reduction == "mean":
        return huber.mean()
    elif reduction == "sum":
        return huber.sum()
    return huber


def ict_adaptive_huber_c(latent_shape: tuple[int, ...], *, mean_reduction: bool = True) -> float:
    """Song & Dhariwal (ICLR 2024) dimensional Pseudo-Huber threshold c = 0.00054 * sqrt(d)."""
    if mean_reduction:
        return 0.00054
    dim = 1
    for s in latent_shape[1:]:
        dim *= max(1, int(s))
    return 0.00054 * (float(dim) ** 0.5)


def consistency_scaling(
    timesteps: torch.Tensor, sigma_data: float = 0.5
) -> tuple[torch.Tensor, torch.Tensor]:
    """Computes analytical boundary condition coefficients c_skip(t) and c_out(t)
    guaranteeing that f_theta(x_0, 0, c) = x_0 at t=0.

    c_skip(t) = sigma_data^2 / ((t - 0)^2 + sigma_data^2)
    c_out(t) = (t - 0) * sigma_data / sqrt(t^2 + sigma_data^2)
    """
    t = timesteps.clamp(min=0.0, max=1.0)
    sigma_data_sq = sigma_data ** 2
    c_skip = sigma_data_sq / (t ** 2 + sigma_data_sq)
    c_out = (t * sigma_data) / torch.sqrt(t ** 2 + sigma_data_sq)
    return c_skip, c_out


def consistency_flow_step(
    x_next: torch.Tensor,
    t_next: float,
    t_curr: float,
    teacher_v: torch.Tensor,
    solver: str = "euler",
    *,
    teacher_v_mid: torch.Tensor | None = None,
) -> torch.Tensor:
    """Take a 1st-order Euler or 2nd-order Midpoint / RF-Solver ODE step from t_next -> t_curr."""
    dt = t_curr - t_next
    if solver in ("midpoint", "rf_solver") and teacher_v_mid is not None:
        return x_next + dt * teacher_v_mid
    return x_next + dt * teacher_v


def meanflow_average_velocity_loss(
    u_pred: torch.Tensor,
    v_inst: torch.Tensor,
    du_dt: torch.Tensor,
    r: torch.Tensor | float,
    t: torch.Tensor | float,
    *,
    huber_c: float = 0.00054,
    spatial_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """MeanFlow Identity loss (Geng et al., NeurIPS 2025 Oral): u_tgt = sg(v - (t - r) * du/dt)."""
    dt_val = torch.as_tensor(t, device=u_pred.device, dtype=torch.float32) - torch.as_tensor(
        r, device=u_pred.device, dtype=torch.float32
    )
    if dt_val.ndim == 1:
        dt_val = dt_val.reshape(-1, *([1] * (u_pred.ndim - 1)))
    target = (v_inst.float() - dt_val * du_dt.float()).detach()
    pred_f = u_pred.float()
    if spatial_mask is not None:
        m = _normalize_spatial_mask_4d(
            spatial_mask, pred_f.shape[0], pred_f.shape[-2], pred_f.shape[-1], pred_f.device
        )
        m_apply = m.unsqueeze(2) if pred_f.ndim == 5 else m
        pred_f = pred_f * m_apply + target * (1.0 - m_apply)
    return pseudo_huber_loss(pred_f, target, c=huber_c)


def consistency_distillation_loss(
    student_net: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    target_net: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    teacher_v_fn: Callable[[torch.Tensor, float], torch.Tensor],
    clean_latent: torch.Tensor,
    noise: torch.Tensor,
    t_next: float,
    t_curr: float,
    huber_c: float = 0.001,
    spatial_mask: torch.Tensor | None = None,
    solver: str = "euler",
    teacher_v_mid_fn: Callable[[torch.Tensor, float], torch.Tensor] | None = None,
    ict_weighting: bool = False,
    euler_flow_parameterization: bool = False,
) -> CFMLossOutput:
    """Calculates the Consistency Flow Matching distillation loss for one batch step.

    Args:
        student_net: Trainable student model F_theta(x_t, t).
        target_net: Frozen / EMA target model F_theta^-(x_t, t).
        teacher_v_fn: Teacher ODE vector field evaluator v_phi(x_t, t).
        clean_latent: x_0 UI latent tensor.
        noise: Standard Gaussian noise tensor.
        t_next: Upper discrete timestep t_{n+1} in (0, 1].
        t_curr: Lower discrete timestep t_n in [0, 1), t_curr < t_next.
        huber_c: Pseudo-Huber loss curvature parameter (default: 0.001).
        spatial_mask: Optional binary keep-mask zeroing PII blurred regions.
        solver: ODE integrator ("euler" default, or "midpoint" / "rf_solver" for O(dt^3) accuracy).
        teacher_v_mid_fn: Optional midpoint teacher velocity oracle when solver="midpoint".
        ict_weighting: Enable Song & Dhariwal (ICLR 2024) time-interval weighting 1/Delta t.
    """
    device = clean_latent.device
    dtype = clean_latent.dtype
    bsz = clean_latent.shape[0]

    # Optimal transport linear flow interpolation at t_{n+1}:
    # x_t = (1 - t) * clean + t * noise
    x_next = (1.0 - t_next) * clean_latent + t_next * noise

    # Teacher integrates from t_{n+1} to t_n using Euler or 2nd-order Midpoint (RF-Solver)
    with torch.no_grad():
        v_teacher = teacher_v_fn(x_next, t_next)
        v_mid = None
        if solver in ("midpoint", "rf_solver"):
            dt = t_curr - t_next
            x_mid = x_next + 0.5 * dt * v_teacher
            t_mid = 0.5 * (t_curr + t_next)
            oracle = teacher_v_mid_fn if teacher_v_mid_fn is not None else teacher_v_fn
            v_mid = oracle(x_mid, t_mid)
        x_curr_teacher = consistency_flow_step(x_next, t_next, t_curr, v_teacher, solver=solver, teacher_v_mid=v_mid)

    # Dynamic timestep broadcasting matching latent tensor dimensions (4D spatial or 3D sequence)
    t_shape = (bsz,) + (1,) * (clean_latent.ndim - 1)

    t_next_tensor = torch.full(t_shape, t_next, device=device, dtype=dtype)
    if euler_flow_parameterization:
        # When student_net / target_net already return the Flow-Matching Euler clean endpoint
        # f(x_t, t) = x_t - t * v(x_t, t), boundary condition f(x_0, 0) = x_0 holds directly
        # without secondary EDM c_skip/c_out rescaling (which would introduce non-zero bias).
        f_student = student_net(x_next, t_next_tensor)
    else:
        c_skip_next, c_out_next = consistency_scaling(t_next_tensor)
        f_student = c_skip_next * x_next + c_out_next * student_net(x_next, t_next_tensor)

    # Target EMA network evaluates at (x_curr_teacher, t_curr)
    with torch.no_grad():
        t_curr_tensor = torch.full(t_shape, t_curr, device=device, dtype=dtype)
        if euler_flow_parameterization:
            f_target = target_net(x_curr_teacher, t_curr_tensor)
        else:
            c_skip_curr, c_out_curr = consistency_scaling(t_curr_tensor)
            f_target = c_skip_curr * x_curr_teacher + c_out_curr * target_net(x_curr_teacher, t_curr_tensor)

    if spatial_mask is not None:
        m = _normalize_spatial_mask_4d(
            spatial_mask, f_student.shape[0], f_student.shape[-2], f_student.shape[-1], device
        )
        m_apply = m.unsqueeze(2) if f_student.ndim == 5 else m
        f_stu_masked = f_student.float() * m_apply + f_target.detach().float() * (1.0 - m_apply)
        loss = pseudo_huber_loss(f_stu_masked, f_target.detach().float(), c=huber_c)
    else:
        loss = pseudo_huber_loss(f_student, f_target.detach(), c=huber_c)

    if ict_weighting:
        dt_scale = min(4.0, 0.25 / max(1e-2, abs(float(t_next) - float(t_curr))))
        loss = loss * dt_scale

    return CFMLossOutput(
        loss=loss,
        consistency_term=loss.detach(),
        pseudo_huber_term=loss.detach(),
        student_pred=f_student.detach(),
        target_pred=f_target.detach(),
    )
