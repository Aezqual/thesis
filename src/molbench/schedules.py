"""Epoch-indexed warmup/cosine; stay at a nonzero floor after annealing."""
import math

def learning_rate_factor(epoch_index, config):
    warmup = int(config.get("warmup_epochs", 0))
    end = int(config["cosine_t_max"])
    floor = float(config["eta_min"]) / float(config["lr"])
    if warmup and epoch_index < warmup:
        return (epoch_index + 1) / warmup
    progress = min(1.0, max(0.0, (epoch_index - warmup) / (end - warmup)))
    return floor + (1 - floor) * (1 + math.cos(math.pi * progress)) / 2
