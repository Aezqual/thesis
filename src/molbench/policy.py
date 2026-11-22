"""Training policy checks. All numeric safety settings are engineering choices."""
from __future__ import annotations

import warnings


def schedule_policy(config, warn=True):
    maximum = int(config["max_epochs"])
    patience = int(config["patience"])
    # T_max counts scheduler steps, not epochs. The final epoch trains at eta_min.
    t_max = int(config.get("cosine_t_max", maximum - 1))
    minimum = int(config.get("min_epochs", t_max + 1))
    if not (maximum >= 2 and patience > 0 and 1 <= t_max < minimum <= maximum):
        raise ValueError("Require 1 <= cosine_t_max < min_epochs <= max_epochs and patience > 0. "
                         "Early stopping must not interrupt the annealing period.")
    if warn and patience < maximum / 3:
        warnings.warn(f"patience={patience} < max_epochs/3={maximum/3:.1f}. "
                      f"Stopping is disabled until {minimum} completed epochs. "
                      "With min_epochs=max_epochs this is fixed-length training, not early stopping.",
                      UserWarning, stacklevel=2)
    warmup = int(config.get("warmup_epochs", 0))
    if not (0 <= warmup < t_max):
        raise ValueError("Require 0 <= warmup_epochs < cosine_t_max")
    if not (0 <= float(config.get("eta_min", 0.0)) <= float(config.get("lr", 1.0))):
        raise ValueError("eta_min must be between zero and the initial learning rate")
    return {"max_epochs": maximum, "patience": patience, "cosine_t_max": t_max,
            "min_epochs": minimum, "warmup_epochs": warmup, "eta_min": float(config.get("eta_min", 0.0))}


def should_stop(epoch, stale, policy):
    return (epoch >= policy["max_epochs"] or
            (epoch >= policy["min_epochs"] and stale >= policy["patience"]))


def session_budget(platform_hours, safety_hours=1.0):
    if not (platform_hours > safety_hours >= 0.5):
        raise ValueError("Set the actual platform limit and leave at least 0.5 hours for output saving.")
    return platform_hours - safety_hours
