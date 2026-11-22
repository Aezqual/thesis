# --- Resumable training of one seed (protocol v2: the test split is NOT touched during training) + final_test (test evaluated once, after training) ---

HIST_KEYS = ["lr", "train_loss", "train_acc", "val_loss", "val_acc", "val_metric", "test_loss", "test_acc", "test_metric", "seconds", "train_seconds", "eval_seconds",
             "max_temp_c", "oom_skipped", "nonfinite_skipped", "grad_norm_mean", "grad_norm_max", "ema_val_metric", "ema_test_metric"]
TIMING_KEYS = ("seconds", "train_seconds", "eval_seconds", "max_temp_c")     # differ between two otherwise identical runs
NAN = float("nan")

def seed_dir(seed):
    return CHECKPOINT_DIR / f"seed{seed}"

def load_progress(seed, ckpt_dir=None):
    try:
        return json.load(open(Path(ckpt_dir or seed_dir(seed)) / "progress.json"))
    except (OSError, ValueError):
        return None

def identity(rc, seed):
    d = {k: rc[k] for k in sorted(rc) if k not in HASH_EXCLUDED_KEYS}
    d["ema_decay"] = float(EMA_DECAY) if EMA_ENABLED else None
    d["protocol"] = PROTOCOL
    d["seed"] = int(seed)
    return d

def _nanify(xs):
    return [NAN if x is None else float(x) for x in (xs or [])]      # progress.json stores NaN as null

def _best(hist, vkey, tkey):
    v, t = _nanify(hist.get(vkey)), _nanify(hist.get(tkey))
    b = best_index(v)
    if b < 0:
        return dict(epoch=-1, val_metric=NAN, test_metric=NAN)
    return dict(epoch=b, val_metric=v[b], test_metric=t[b] if b < len(t) else NAN)

def best_of(hist):
    """Raw weights: the epoch with the best validation score in the metric's direction (first one on ties); its test score is NaN until final_test has run."""
    return _best(hist, "val_metric", "test_metric")

def best_ema_of(hist):
    """EMA weights: the same rule on the EMA validation curve."""
    return _best(hist, "ema_val_metric", "ema_test_metric")

def typical_epoch_seconds(hist):
    xs = hist["seconds"][-3:]
    return float(np.median(xs)) if xs else None

def save_preds(path, epoch, va, te=None, val_idx=None, test_idx=None):
    """Validation outputs (graphs x tasks, float32: logits for classification, predictions for regression) plus targets (NaN = unlabelled) and the split indices.
    Test outputs are added only by final_test."""
    arrs = dict(val_pred=va["y_pred"].astype(np.float32), val_y=va["y_true"].astype(np.float32), epoch=np.int64(epoch), val_metric=np.float64(va["score"]),
                pred_kind=np.array("prediction" if TASK_TYPE == "regression" else "logits"), metric=np.array(METRIC))
    if te is not None:
        arrs.update(test_pred=te["y_pred"].astype(np.float32), test_y=te["y_true"].astype(np.float32), test_metric=np.float64(te["score"]))
    if val_idx is not None:
        arrs["val_idx"] = np.asarray(val_idx)
    if test_idx is not None and te is not None:
        arrs["test_idx"] = np.asarray(test_idx)
    safe_npz_save(path, **arrs)

def _read_final(ckpt_dir):
    try:
        return json.load(open(Path(ckpt_dir) / "progress.json")).get("final")
    except (OSError, ValueError):
        return None

def _hist_with_final(hist, fin):
    """History with the final test score put back at the two selected epochs (a resumed run reloads the NaN history from last.pt, which would otherwise erase them)."""
    h = {k: list(v) for k, v in hist.items()}
    n = len(h["val_metric"])
    for name, key in (("raw", "test_metric"), ("ema", "ema_test_metric")):
        if fin and name in fin and fin[name]["epoch"] < n:
            if len(h.get(key, [])) != n:
                h[key] = [NAN] * n
            h[key][fin[name]["epoch"]] = fin[name]["test_metric"]
    return h

def run_seed(seed, loaders, rc, ckpt_dir, deadline=None, stop_after_epochs=None, only_task=None, val_idx=None, test_idx=None, return_state=False):
    """Trains one seed. Evaluates VALIDATION only (raw and EMA weights) every epoch; keeps best.pt / best_ema.pt chosen on the validation score. Never evaluates the test split.
    Returns dict(status, history, best, params, resumed_from, epochs_done). status: finished | paused_time_budget | stopped_for_test"""
    train_loader, val_loader, _test_loader_unused = loaders
    ckpt_dir = Path(ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    sampler = getattr(train_loader, "sampler", None)
    if isinstance(sampler, EpochShuffleSampler):
        sampler.seed = int(seed)                                      # the batch order of epoch e depends only on (seed, e)
    set_seed(seed)
    model = build_model(rc).to(DEVICE)
    n_params = count_params(model)
    opt, sched = make_opt_sched(model, rc)
    hist, start, resumed_from = {k: [] for k in HIST_KEYS}, 0, 0
    ident = identity(rc, seed)
    ema = EMA(model, EMA_DECAY) if EMA_ENABLED else None
    try:
        resume_log = list(json.load(open(ckpt_dir / "progress.json")).get("resumes", []))
    except (OSError, ValueError):
        resume_log = []

    ck = safe_torch_load(ckpt_dir / "last.pt")
    if ck is not None:
        if ck["identity"] != ident:
            raise RuntimeError(f"Checkpoint in {ckpt_dir} belongs to a different configuration/seed/protocol:\n  saved {ck['identity']}\n  now   {ident}\n"
                               "Move that folder away if you really want to start over.")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        sched.load_state_dict(ck["scheduler"])
        hist, start = ck["history"], int(ck["epochs_done"])
        for k in HIST_KEYS:
            hist.setdefault(k, [])
        resumed_from = start
        if start < rc["max_epoch"]:
            try:
                prev_gpus = {e["gpu"] for e in resume_log} | {(json.load(open(ckpt_dir / "progress.json")).get("env") or {}).get("gpu")}
            except (OSError, ValueError):
                prev_gpus = set()
            resume_log.append(dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), from_epoch=start, gpu=ENV_INFO["gpu"], torch=ENV_INFO.get("torch")))
            if any(g and g != ENV_INFO["gpu"] for g in prev_gpus):
                print(f"[seed {seed}] WARNING: this seed was started on {prev_gpus - {ENV_INFO['gpu']}} and is resumed on {ENV_INFO['gpu']}. Report it as a mixed-GPU run and do not use it for timing.")
        if ema is not None:
            if ck.get("ema") is not None:
                ema.load(ck["ema"])
            else:
                print(f"[seed {seed}] checkpoint has no EMA state: EMA restarts from the current weights")
        set_rng_state(ck["rng"])
        want = rc["base_lr"] * lr_factor(start, rc["warmup_epochs"], rc["max_epoch"])
        got = opt.param_groups[0]["lr"]
        assert abs(got - want) <= 1e-9 + 1e-6 * want, f"scheduler state mismatch after resume: lr {got} vs expected {want}"
        bi = best_index(hist["val_metric"])
        print(f"[seed {seed}] RESUMED from epoch {start}/{rc['max_epoch']} (lr {got:.2e}, best val {METRIC_LABEL} so far {hist['val_metric'][bi] if bi >= 0 else NAN:.4f})")
    else:
        print(f"[seed {seed}] new run | params {n_params:,} | steps/epoch {math.ceil(len(train_loader.dataset)/train_loader.batch_size)} | {MODEL_LABEL}, {rc['max_epoch']} epochs | protocol {PROTOCOL}")

    def write_progress(status):
        done = status == "finished"
        fin = _read_final(ckpt_dir)
        hh = _hist_with_final(hist, fin)
        atomic_json_dump(_clean(dict(seed=int(seed), dataset=DATASET, metric=METRIC, higher_is_better=HIGHER_IS_BETTER, epochs_done=len(hist["val_metric"]), max_epoch=rc["max_epoch"],
                                     params=n_params, protocol=PROTOCOL, notebook_version=NOTEBOOK_VERSION, arm=ARM, config_hash=CONFIG_HASH, report_name=REPORT_NAME[ARM],
                                     history=hh, best=best_of(hh), best_ema=best_ema_of(hh), final=fin, ema_decay=(EMA_DECAY if EMA_ENABLED else None), status=status, finished=done,
                                     pair=dict(arm=ARM, value_gate=rc.get("value_gate"), pair_bias=rc.get("pair_bias"), variant=rc["variant"], pair_dim=rc["pair_dim"],
                                               triplet_layers=rc["triplet_layers"], pair_dropout=rc["pair_dropout"], spd_mode=rc["spd_mode"], n_spd_buckets=rc["n_spd_buckets"]),
                                     identity=ident, env=ENV_INFO, resumes=resume_log,
                                     exec_settings=dict(pair_cell_budget=rc["pair_cell_budget"], pair_checkpoint=rc["pair_checkpoint"], num_workers=NUM_WORKERS, gpu_mem_fraction=GPU_MEM_FRACTION),
                                     updated=time.strftime("%Y-%m-%d %H:%M:%S"))),
                         ckpt_dir / "progress.json")

    epochs_run_now, status = 0, "finished"
    for epoch in range(start, rc["max_epoch"]):
        if stop_after_epochs is not None and epochs_run_now >= stop_after_epochs:
            status = "stopped_for_test"
            break
        est = typical_epoch_seconds(hist)
        if deadline is not None and time.time() + (est or 0) * 1.05 + 60 > deadline:
            status = "paused_time_budget"
            print(f"[seed {seed}] time budget reached after epoch {epoch}; rerun to continue from here.")
            break
        if isinstance(sampler, EpochShuffleSampler):
            sampler.set_epoch(epoch)
        t0 = time.time()
        lr_now = opt.param_groups[0]["lr"]
        tr = train_epoch(model, train_loader, opt, rc, only_task=only_task, desc=f"seed {seed} epoch {epoch+1}/{rc['max_epoch']}", ema=ema)
        t_train = time.time() - t0                       # training steps INCLUDING the per-step EMA update; excludes evaluation
        thermal_guard()
        t1 = time.time()
        va = evaluate(model, val_loader, only_task=only_task)
        if ema is not None:
            em = ema.averaged(model)
            eva = evaluate(em, val_loader, only_task=only_task)
        else:
            eva = dict(score=NAN)
        t_eval = time.time() - t1                        # validation of the raw weights + validation of the EMA weights (no test pass)
        sched.step()                                    # per epoch, after validation, as in custom_train.py
        secs = time.time() - t0
        bi = best_index(hist["val_metric"])
        improved = is_better(va["score"], hist["val_metric"][bi] if bi >= 0 else WORST_SCORE)          # strict, so ties keep the first epoch
        be = best_index(hist["ema_val_metric"])
        em_improved = ema is not None and is_better(eva["score"], hist["ema_val_metric"][be] if be >= 0 else WORST_SCORE)
        for k, v in zip(HIST_KEYS, [lr_now, tr["loss"], tr["acc"], va["loss"], va["acc"], va["score"], NAN, NAN, NAN, secs, t_train, t_eval,
                                    tr["max_temp"] if tr["max_temp"] is not None else -1, tr["oom"], tr["nonfinite"], tr["gn_mean"], tr["gn_max"], eva["score"], NAN]):
            hist[k].append(v)
        best = best_of(hist)
        if improved:
            safe_torch_save(dict(model=model.state_dict(), epoch=epoch, val_metric=va["score"], identity=ident), ckpt_dir / "best.pt")
            save_preds(ckpt_dir / "best_preds.npz", epoch, va, None, val_idx, test_idx)
        if em_improved:
            safe_torch_save(dict(model=ema.model.state_dict(), epoch=epoch, val_metric=eva["score"], identity=ident), ckpt_dir / "best_ema.pt")
            save_preds(ckpt_dir / "best_ema_preds.npz", epoch, eva, None, val_idx, test_idx)
        safe_torch_save(dict(identity=ident, epochs_done=epoch + 1, ema=(ema.state() if ema is not None else None), model=model.state_dict(), optimizer=opt.state_dict(), scheduler=sched.state_dict(),
                             history=hist, best=best, rng=get_rng_state(), saved=time.strftime("%Y-%m-%d %H:%M:%S")), ckpt_dir / "last.pt")
        write_progress("running" if epoch + 1 < rc["max_epoch"] else "finished")
        epochs_run_now += 1
        eta_h = (rc["max_epoch"] - (epoch + 1)) * (typical_epoch_seconds(hist) or secs) / 3600
        temp_txt = f"{tr['max_temp']}C" if tr["max_temp"] is not None else "n/a"
        skip_txt = (f" | OOM-skipped {tr['oom']}" if tr["oom"] else "") + (f" | NON-FINITE-skipped {tr['nonfinite']}" if tr["nonfinite"] else "")
        print(f"[seed {seed}] epoch {epoch+1:3d}/{rc['max_epoch']} | lr {lr_now:.2e} | train loss {tr['loss']:.4f} | val {METRIC_LABEL} {va['score']:.4f} | best val {best['val_metric']:.4f} @ep{best['epoch']+1} | "
              f"EMA val {eva['score']:.4f} | {secs:.0f}s (train {t_train:.0f}s, eval {t_eval:.0f}s) | GPU max {temp_txt} | ETA<= {eta_h:.1f}h{skip_txt}")

    if len(hist["val_metric"]) >= rc["max_epoch"]:
        status = "finished"
    write_progress(status)
    out = dict(status=status, history=hist, best=best_of(hist), params=n_params, resumed_from=resumed_from, epochs_done=len(hist["val_metric"]))
    if return_state:                                    # debug cell only (resume check): the live objects
        out.update(model=model, ema=ema, optimizer=opt, scheduler=sched)
    return out


def final_test(seed, loaders, rc, ckpt_dir, only_task=None, val_idx=None, test_idx=None, allow_partial=False):
    """THE ONLY PLACE WHERE THE TEST SPLIT IS EVALUATED. Runs once per seed, after training has finished and the validation checkpoints are fixed.
    Loads best.pt (raw) and best_ema.pt (EMA), re-checks that their validation score equals the one recorded during training, evaluates test once for each, and writes the result
    and the selected epochs into progress.json (key 'final'). A second call returns the stored result and does NOT evaluate test again."""
    train_loader, val_loader, test_loader = loaders
    ckpt_dir = Path(ckpt_dir)
    prog = json.load(open(ckpt_dir / "progress.json"))
    if prog.get("final"):
        print(f"[seed {seed}] final test result already recorded ({prog['final']['test_evaluated_at']}); test is not evaluated again")
        return prog["final"]
    if not (prog.get("finished") or allow_partial):
        raise RuntimeError(f"seed {seed}: training is not finished ({prog['epochs_done']}/{prog['max_epoch']} epochs). The test split is evaluated only after training.")
    hist = prog["history"]
    for k in HIST_KEYS:
        hist.setdefault(k, [])
    ident = identity(rc, seed)
    model = build_model(rc).to(DEVICE)
    final = dict(protocol=PROTOCOL, checkpoint_rule=CHECKPOINT_RULE, metric=METRIC, higher_is_better=HIGHER_IS_BETTER, test_passes=0)
    plans = [("raw", "best.pt", "best_preds.npz", _nanify(hist["val_metric"]), "test_metric")]
    if EMA_ENABLED:
        plans.append(("ema", "best_ema.pt", "best_ema_preds.npz", _nanify(hist["ema_val_metric"]), "ema_test_metric"))
    n = len(hist["val_metric"])
    hist["test_loss"], hist["test_acc"], hist["test_metric"], hist["ema_test_metric"] = [NAN] * n, [NAN] * n, [NAN] * n, [NAN] * n
    for name, fn, pfn, vcurve, tkey in plans:
        ck = safe_torch_load(ckpt_dir / fn)
        if ck is None:
            raise FileNotFoundError(f"{ckpt_dir / fn} is missing: cannot run the final test for the {name} weights")
        assert ck["identity"] == ident, f"{fn}: checkpoint identity differs from the current configuration"
        epoch = best_index(vcurve)
        assert int(ck["epoch"]) == epoch, f"{fn} was saved at epoch {int(ck['epoch'])+1} but the best validation epoch of the history is {epoch+1}"
        model.load_state_dict(ck["model"])
        va = evaluate(model, val_loader, only_task=only_task)
        recheck = abs(va["score"] - vcurve[epoch])
        assert recheck < 1e-3, f"{fn}: validation {METRIC_LABEL} re-evaluated {va['score']:.5f} vs recorded {vcurve[epoch]:.5f}: the checkpoint is not the one selected during training"
        te = evaluate(model, test_loader, only_task=only_task)
        final["test_passes"] += 1
        hist[tkey][epoch] = te["score"]
        if name == "raw":
            hist["test_loss"][epoch], hist["test_acc"][epoch] = te["loss"], te["acc"]
        final[name] = dict(epoch=epoch, epoch_1based=epoch + 1, val_metric=float(vcurve[epoch]), val_metric_recheck=float(va["score"]), test_metric=float(te["score"]), checkpoint=str(ckpt_dir / fn),
                           checkpoint_sha256_16=sha16(ckpt_dir / fn), checkpoint_mtime=time.strftime("%Y-%m-%d %H:%M:%S", time.localtime((ckpt_dir / fn).stat().st_mtime)))
        save_preds(ckpt_dir / pfn, epoch, va, te, val_idx, test_idx)
    final["test_evaluated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    n_oom, n_nf = int(np.nansum(_nanify(hist.get("oom_skipped")))), int(np.nansum(_nanify(hist.get("nonfinite_skipped"))))
    final["oom_skipped"], final["nonfinite_skipped"] = n_oom, n_nf
    if n_oom or n_nf:
        print(f"[seed {seed}] WARNING: {n_oom} batch(es) skipped for out-of-memory and {n_nf} step(s) skipped for a non-finite loss/gradient. A confirmatory run should have 0 of each; report the skips.")
    prog["history"], prog["final"] = hist, final
    prog["best"], prog["best_ema"] = best_of(hist), best_ema_of(hist)
    atomic_json_dump(_clean(prog), ckpt_dir / "progress.json")
    print(f"[seed {seed}] FINAL TEST (evaluated once): raw epoch {final['raw']['epoch_1based']} val {final['raw']['val_metric']:.4f} test {final['raw']['test_metric']:.4f}" +
          (f" | EMA epoch {final['ema']['epoch_1based']} val {final['ema']['val_metric']:.4f} test {final['ema']['test_metric']:.4f}" if "ema" in final else "") + f" ({METRIC_LABEL}, {DIRECTION})")
    return final


def restore_checkpoints():
    """Pull in progress from a downloaded Kaggle output (RESTORE_DIR) or an attached Kaggle input; the furthest-along copy wins."""
    def epochs_done(d):
        try:
            return int(json.load(open(Path(d) / "progress.json"))["epochs_done"])
        except Exception:
            return -1
    roots = [RESTORE_DIR] + ([Path("/kaggle/input")] if IS_KAGGLE else [])
    n = 0
    for root in roots:
        if not root.exists():
            continue
        try:
            for prog in root.rglob("progress.json"):
                sd = prog.parent
                if sd.parent.name != RUN_TAG or not sd.name.startswith("seed"):
                    continue
                dst = CHECKPOINT_DIR / sd.name
                if epochs_done(sd) > epochs_done(dst):
                    dst.mkdir(parents=True, exist_ok=True)
                    shutil.copytree(sd, dst, dirs_exist_ok=True, copy_function=shutil.copyfile)
                    n += 1
                    print(f"  restored {sd.name}: {epochs_done(sd)} epochs from {sd}")
        except Exception as e:
            print(f"  restore scan of {root} skipped ({type(e).__name__}: {e})")
    print(f"Restored {n} seed folder(s).")
