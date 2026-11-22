"""Predeclared V7 research settings, not verified optima or copied leader models.

See HYPERPARAMETER_PROVENANCE.md. Values adapted to the custom architectures are
explicit engineering choices; sources do not establish their performance.
"""
from copy import deepcopy

PROFILE = "dataset_specific_v7"
MODEL_SETTINGS = {
    # hidden, layers, feature dropout, initial learning rate
    "g01_bondgate_jk": ((300, 5, .5, 1e-3), (300, 5, 0., 1e-3)),
    "g02_moment_router": ((300, 5, .3, 5e-4), (300, 5, .1, 5e-4)),
    "g03_atom_bond_dual": ((300, 5, .3, 1e-3), (300, 5, 0., 1e-3)),
    "g04_diffusion_mix": ((256, 5, .3, 5e-4), (300, 5, .1, 5e-4)),
    "g05_ring_context": ((300, 5, .3, 5e-4), (300, 5, .1, 5e-4)),
    "g06_latent_relay": ((128, 5, .1, 1e-4), (256, 5, .2, 5e-4)),
    "g07_bond_path_former": ((128, 5, .1, 1e-4), (256, 5, .2, 3e-4)),
    "g08_assay_queries": ((128, 5, .3, 3e-4), (300, 5, .1, 5e-4)),
    "g09_triad_refiner": ((128, 4, .1, 1e-4), (192, 5, .1, 3e-4)),
    "g10_recycle_triad": ((128, 4, .1, 1e-4), (192, 5, .1, 1e-4)),
}


def dataset_candidates(model, dataset):
    from .policy import schedule_policy
    if model not in MODEL_SETTINGS or dataset not in ("ogbg-molhiv", "ogbg-molpcba"):
        raise ValueError((model, dataset))
    hiv = dataset == "ogbg-molhiv"
    hidden, layers, dropout, lr = MODEL_SETTINGS[model][0 if hiv else 1]
    attention = int(model[1:3]) >= 6
    triangle = int(model[1:3]) >= 9
    maximum, minimum, patience = (150, 100, 50) if hiv else (300, 200, 100)
    cfg = dict(model=model, config_revision=PROFILE, hidden=hidden, layers=layers,
               dropout=dropout, lr=lr, optimizer="AdamW" if attention else "Adam",
               weight_decay=1e-5, max_epochs=maximum, min_epochs=minimum,
               patience=patience, cosine_t_max=minimum-1, eta_min=1e-5,
               warmup_epochs=5 if attention else 0,
               batch_size=32 if triangle else 64 if attention else 256,
               max_nodes=2048 if triangle else 4096 if attention else 8192,
               pair_cells=80000 if triangle else 150000 if attention else 1000000000,
               amp=False, fp32_retry=True, max_nonfinite_batches=100,
               grad_clip=1.0, pos_weight="none", rank_weight=0.0,
               cycles=3, relay_tokens=8, ablation="none", virtual_node=True,
               pooling="mean", normalization="batch", residual=True, head_layers=2,
               initialize_prior=True, candidate="A_plain_bce",
               provenance="V7 engineering adaptation; see HYPERPARAMETER_PROVENANCE.md")
    # One controlled difference. HIV compares losses at identical capacity;
    # PCBA tests a lower LR. Neither is asserted to be the better candidate.
    other = deepcopy(cfg)
    if hiv:
        other.update(pos_weight="sqrt", rank_weight=.05,
                     candidate="B_sqrt_weight_and_pairwise_loss")
    else:
        other.update(lr=lr/2, candidate="B_half_learning_rate")
    for item in (cfg, other):
        schedule_policy(item, warn=False)
    return [cfg, other]


def workload_projection(configs, measured_seconds=None, seeds=(28, 87, 11)):
    """Arithmetic only. Measurements must match dataset/config/precision/hardware."""
    from .common import digest
    measured_seconds = measured_seconds or {}
    rows = []
    for cfg in configs:
        key = digest(cfg)
        seconds = measured_seconds.get(key)
        if seconds is not None and seconds <= 0:
            raise ValueError("A measured epoch duration must be positive")
        rows.append(dict(candidate=cfg.get("candidate", "reference"), config_sha256=key,
                         seeds=len(seeds), max_epochs=cfg["max_epochs"],
                         measured_seconds_per_epoch=seconds,
                         maximum_training_hours=(None if seconds is None else
                             seconds * cfg["max_epochs"] * len(seeds) / 3600)))
    return rows
