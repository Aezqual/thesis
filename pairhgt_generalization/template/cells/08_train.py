# --- Loss, metric, selection direction, LR schedule (GPS regime), EMA, training step, one epoch of training / evaluation ---

def masked_bce(logits, y):
    """Mean BCE-with-logits over the OBSERVED entries only. Same as the official GraphGPS loss (graphgps/loss/multilabel_classification_loss.py):
        is_labeled = y == y            # NaN != NaN, so missing targets are False
        loss = BCEWithLogits(logits[is_labeled], y[is_labeled])      # mean over observed entries
    Missing targets are removed by INDEXING before any arithmetic (a 0/1 mask would not work: NaN * 0 = NaN). For one binary task without
    missing labels (molhiv) this is GraphGym's compute_loss for binary classification (BCEWithLogits, mean)."""
    is_labeled = y == y
    if not bool(is_labeled.any()):
        return logits.sum() * 0.0
    return F.binary_cross_entropy_with_logits(logits[is_labeled].float(), y[is_labeled].float())

def l1_loss(pred, y):
    """graphgps/loss/l1.py with loss_fun 'l1': nn.L1Loss() = mean absolute error over every entry of the batch."""
    return F.l1_loss(pred.float(), y.float())

def task_loss(out, y):
    return l1_loss(out, y) if TASK_TYPE == "regression" else masked_bce(out, y)

def eval_ap(y_true, y_pred):
    """graphgps/metrics_ogb.py eval_ap: mean average precision over tasks that have both classes, each over its labelled graphs. Called on logits, like the official logger."""
    aps = []
    for i in range(y_true.shape[1]):
        if np.sum(y_true[:, i] == 1) > 0 and np.sum(y_true[:, i] == 0) > 0:
            lab = y_true[:, i] == y_true[:, i]
            aps.append(average_precision_score(y_true[lab, i], y_pred[lab, i]))
    return float(sum(aps) / len(aps)) if aps else float("nan")

_OGB_EVALUATORS = {}
def eval_rocauc_ogb(y_true, y_pred):
    """ogb.graphproppred.Evaluator(DATASET)['rocauc'] (the official molhiv metric). Rank based, so logits can be passed directly."""
    if DATASET not in _OGB_EVALUATORS:
        _OGB_EVALUATORS[DATASET] = Evaluator(DATASET)
    if not ((y_true == 1).any() and (y_true == 0).any()):
        return float("nan")
    return float(_OGB_EVALUATORS[DATASET].eval({"y_true": y_true, "y_pred": y_pred})["rocauc"])

def eval_mae(y_true, y_pred):
    """graphgps/logger.py CustomLogger.regression: sklearn mean_absolute_error(true, pred) (uniform average over targets = mean over all entries)."""
    return float(mean_absolute_error(y_true, y_pred))

def eval_metric(y_true, y_pred):
    if METRIC == "ap":
        return eval_ap(y_true, y_pred)
    if METRIC == "rocauc":
        return eval_rocauc_ogb(y_true, y_pred)
    if METRIC == "mae":
        return eval_mae(y_true, y_pred)
    raise ValueError(METRIC)

WORST_SCORE = -math.inf if HIGHER_IS_BETTER else math.inf

def is_better(a, b, higher=None):
    """a strictly better than b in the metric's direction (NaN is never better). Strict, so ties keep the first epoch."""
    higher = HIGHER_IS_BETTER if higher is None else higher
    return a == a and math.isfinite(a) and (a > b if higher else a < b)

def best_index(curve, higher=None):
    """Index of the best finite value of a validation curve in the metric's direction, first one on ties (-1 if none)."""
    higher = HIGHER_IS_BETTER if higher is None else higher
    v = np.array([np.nan if x is None else float(x) for x in curve], dtype=float)
    if not len(v) or not np.isfinite(v).any():
        return -1
    v = np.where(np.isfinite(v), v, np.nan)
    return int(np.nanargmax(v) if higher else np.nanargmin(v))

def lr_factor(epoch, warmup, total):
    """extra_optimizers.get_cosine_schedule_with_warmup (num_cycles=0.5). Called per EPOCH, so epoch 0 has factor 1e-6."""
    if epoch < warmup:
        return max(1e-6, float(epoch) / float(max(1, warmup)))
    progress = float(epoch - warmup) / float(max(1, total - warmup))
    return max(0.0, 0.5 * (1.0 + math.cos(math.pi * 0.5 * 2.0 * progress)))

def make_opt_sched(model, rc):
    opt = torch.optim.AdamW(model.parameters(), lr=rc["base_lr"], weight_decay=rc["weight_decay"])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda ep: lr_factor(ep, rc["warmup_epochs"], rc["max_epoch"]))
    return opt, sched

def prep_y(y, only_task=None):
    """Debug helper (classification): keep only one task's labels (all other entries become NaN, i.e. unlabelled)."""
    if only_task is None:
        return y
    out = torch.full_like(y, float("nan"))
    out[:, only_task] = y[:, only_task]
    return out


class EMA:
    """Exponential moving average of the whole state dict (weights AND BatchNorm running statistics). Updated after every applied optimizer step.
    decay_t = min(decay, (1 + n) / (10 + n)) so the first steps are not dominated by the random init. Evaluation uses a separate copy of the model that gets the shadow state."""
    def __init__(self, model, decay):
        self.decay, self.n = float(decay), 0
        sd = model.state_dict()
        self.shadow = {k: v.detach().clone() for k, v in sd.items()}
        self._fk = [k for k, v in sd.items() if v.dtype.is_floating_point]
        self._src = [sd[k] for k in self._fk]                       # views into the live parameters / buffers (updated in place by the optimizer and BatchNorm)
        self._dst = [self.shadow[k] for k in self._fk]
        self.model = copy.deepcopy(model).eval()
    @torch.no_grad()
    def update(self):
        self.n += 1
        d = min(self.decay, (1.0 + self.n) / (10.0 + self.n))
        torch._foreach_mul_(self._dst, d)
        torch._foreach_add_(self._dst, self._src, alpha=1.0 - d)
    @torch.no_grad()
    def sync_nonfloat(self, model):
        for k, v in model.state_dict().items():
            if not v.dtype.is_floating_point:
                self.shadow[k].copy_(v)
    def averaged(self, model):
        self.sync_nonfloat(model)
        self.model.load_state_dict(self.shadow)
        return self.model
    def state(self):
        return dict(shadow={k: v.detach().cpu() for k, v in self.shadow.items()}, n=self.n, decay=self.decay)
    def load(self, st):
        for k, v in st["shadow"].items():
            self.shadow[k].copy_(v.to(self.shadow[k].device))
        self.n, self.decay = int(st["n"]), float(st["decay"])

class SimulatedPowerCut(RuntimeError):
    """Raised by train_epoch at SIMULATE_CRASH['at_step'] (debug cell only), as a power cut in the middle of an epoch would stop the process."""
SIMULATE_CRASH = dict(at_step=None)

def train_step(model, batch, y, opt, rc, stats=False):
    """One training step (GPS regime): task loss, ONE gradient clip, one AdamW step. Returns None for a non-finite loss/gradient (step skipped, nothing applied, counted in history['nonfinite_skipped']).
    The official GraphGPS code has no such guard; here it is a safety net only: a confirmatory run must report nonfinite_skipped = 0 (checked in the manifest)."""
    opt.zero_grad(set_to_none=True)
    out = model(batch)
    loss = task_loss(out, y)
    if not bool(torch.isfinite(loss)):
        opt.zero_grad(set_to_none=True)
        return None
    loss.backward()
    gn = torch.nn.utils.clip_grad_norm_(model.parameters(), rc["clip_grad_norm"])
    if not bool(torch.isfinite(gn)):
        opt.zero_grad(set_to_none=True)
        return None
    opt.step()
    opt.zero_grad(set_to_none=True)
    return dict(loss=float(loss.detach()), logits=out.detach(), gn=float(gn))

def train_epoch(model, loader, opt, rc, only_task=None, desc="", ema=None, max_steps=None):
    model.train()
    opt.zero_grad(set_to_none=True)
    loss_sum, n_graphs, n_oom, n_nonfinite, temps, gns = 0.0, 0, 0, 0, [], []
    correct, labelled = 0, 0
    for it, batch in enumerate(tqdm(loader, desc=desc, leave=False, mininterval=30)):
        if max_steps is not None and it >= max_steps:
            break
        if SIMULATE_CRASH["at_step"] is not None and it == SIMULATE_CRASH["at_step"]:
            SIMULATE_CRASH["at_step"] = None
            raise SimulatedPowerCut(f"simulated power cut at step {it} of the epoch")
        if it % THERMAL_CHECK_EVERY_STEPS == 0:
            t = thermal_guard()
            if t is not None:
                temps.append(t)
        if DEVICE.type == "cuda" and it % EMPTY_CACHE_EVERY_STEPS == 0 and \
                torch.cuda.memory_reserved() > 0.8 * torch.cuda.get_device_properties(0).total_memory:
            torch.cuda.empty_cache()
        batch = batch.to(DEVICE, non_blocking=True)
        y = prep_y(batch.y, only_task)
        try:
            r = train_step(model, batch, y, opt, rc)
        except torch.cuda.OutOfMemoryError:     # skip the batch and count it (a confirmatory run must report 0)
            opt.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            n_oom += 1
            continue
        if r is None:
            n_nonfinite += 1
            continue
        if ema is not None:
            ema.update()
        bs = batch.num_graphs
        loss_sum += r["loss"] * bs
        n_graphs += bs
        gns.append(r["gn"])
        if TASK_TYPE != "regression":
            ok = y == y
            correct += int(((r["logits"] > 0) == (y > 0.5))[ok].sum())
            labelled += int(ok.sum())
    return dict(loss=loss_sum / max(n_graphs, 1), acc=(correct / max(labelled, 1) if TASK_TYPE != "regression" else float("nan")), oom=n_oom, nonfinite=n_nonfinite,
                max_temp=max(temps) if temps else None,
                gn_mean=float(np.mean(gns)) if gns else float("nan"), gn_max=float(np.max(gns)) if gns else float("nan"))

@torch.no_grad()
def evaluate(model, loader, return_preds=True, only_task=None):
    """Returns the loss, the metric of this dataset (score), label-wise accuracy at threshold 0.5 (classification) and the outputs / targets (float32 numpy)."""
    model.eval()
    preds, trues, loss_sum, n_graphs, correct, labelled = [], [], 0.0, 0, 0, 0
    for batch in loader:
        batch = batch.to(DEVICE, non_blocking=True)
        out = model(batch)
        y = prep_y(batch.y, only_task)
        loss_sum += float(task_loss(out, y)) * batch.num_graphs
        n_graphs += batch.num_graphs
        if TASK_TYPE != "regression":
            ok = y == y
            correct += int(((out > 0) == (y > 0.5))[ok].sum())
            labelled += int(ok.sum())
        preds.append(out.detach().float().cpu())
        trues.append(y.detach().float().cpu())
    y_pred, y_true = torch.cat(preds).numpy(), torch.cat(trues).numpy()
    return dict(loss=loss_sum / max(n_graphs, 1), score=eval_metric(y_true, y_pred), acc=(correct / max(labelled, 1) if TASK_TYPE != "regression" else float("nan")),
                y_pred=y_pred, y_true=y_true)
