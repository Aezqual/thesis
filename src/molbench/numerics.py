"""Recoverable numerical failures with disclosed, checkpointed counters."""
from __future__ import annotations

import torch

from .logging_utils import get_logger
from .models import masked_loss


class NumericalLimitExceeded(FloatingPointError):
    pass


def numeric_state():
    return {"nonfinite_forward_batches": 0, "fp32_recovered_batches": 0,
            "skipped_batches": 0, "skipped_loss_batches": 0,
            "skipped_gradient_batches": 0, "skipped_labeled_values": 0, "events": []}


def restore_buffers(model, saved):
    with torch.no_grad():
        for name, buffer in model.named_buffers():
            buffer.copy_(saved[name])


def safe_training_step(model, optimizer, scaler, inp, y, config, device, counters,
                       *, epoch=0, batch_index=0, indices=(), pos_weight=None, loss_fn=masked_loss):
    """FP32 retry after AMP forward failure; bounded skip if still nonfinite.

    GradScaler skips nonfinite *gradients*. It cannot repair nonfinite logits.
    BatchNorm buffers are rolled back on every discarded forward/update.
    """
    optimizer.zero_grad(set_to_none=True)
    buffers = {name: value.detach().clone() for name, value in model.named_buffers()}
    amp = bool(config.get("amp", False) and device.type == "cuda")
    observed = int(torch.isfinite(y).sum().item())
    limit = int(config.get("max_nonfinite_batches", 100))

    def skipped(reason, kind):
        optimizer.zero_grad(set_to_none=True)
        restore_buffers(model, buffers)
        counters["skipped_batches"] += 1
        counters[kind] += 1
        counters["skipped_labeled_values"] += observed
        event = {"epoch": epoch + 1, "batch": batch_index, "reason": reason,
                 "dataset_indices": [int(i) for i in indices]}
        counters["events"].append(event)
        get_logger().warning("Skipped numerical batch %s/%s: epoch=%s batch=%s reason=%s",
                             counters["skipped_batches"], limit, epoch + 1, batch_index, reason)
        if counters["skipped_batches"] > limit:
            raise NumericalLimitExceeded(f"Numerical skip limit exceeded ({limit}); counters and latest progress are saved.")
        return {"updated": False, "loss": None, "labeled": 0, "reason": reason}

    def forward(enabled):
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=enabled):
            logits = model(inp)
            loss = loss_fn(logits, y, pos_weight,
                           config.get("rank_weight", 0.0))
        finite = bool(torch.isfinite(logits).all().item() and torch.isfinite(loss).item())
        return loss, finite

    loss, finite = forward(amp)
    if not finite:
        counters["nonfinite_forward_batches"] += 1
        if amp and config.get("fp32_retry", True):
            restore_buffers(model, buffers)
            del loss
            loss, finite = forward(False)
            if finite:
                counters["fp32_recovered_batches"] += 1
        if not finite:
            return skipped("nonfinite forward/loss after permitted retry", "skipped_loss_batches")
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    gradients_finite = bool(torch.stack([torch.isfinite(p.grad).all()
                                       for p in model.parameters() if p.grad is not None]).all().item())
    if not gradients_finite:
        if scaler.is_enabled():
            # unscale_ has recorded found_inf, so this step is skipped by GradScaler.
            scaler.step(optimizer)
            scaler.update()
        return skipped("nonfinite gradients; optimizer update skipped", "skipped_gradient_batches")
    if config.get("grad_clip") is not None:
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config["grad_clip"], error_if_nonfinite=False)
        if not bool(torch.isfinite(norm).item()):
            if scaler.is_enabled():
                scaler.update(new_scale=scaler.get_scale() * 0.5)
            return skipped("nonfinite gradient norm; optimizer update skipped", "skipped_gradient_batches")
    scaler.step(optimizer)
    scaler.update()
    return {"updated": True, "loss": float(loss.detach().item()), "labeled": observed, "reason": None}
