# --- Paired comparison PairHGT minus GPS + EMA on the SAME fresh seeds: per-seed differences, mean, sample SD, 95% t-interval (df = n - 1), seeds in favour.
# Raw is compared with raw, EMA with EMA, from the same runs. For MAE (lower is better) a NEGATIVE difference favours PairHGT. Plus the GPS sanity line. ---
from scipy import stats as _st

def paired_stats(d, conf=0.95):
    d = [float(x) for x in d if x == x]
    n = len(d)
    out = dict(n=n, diffs=d, mean=float(np.mean(d)) if n else NAN, sd=sample_sd(d), lo=NAN, hi=NAN, t_stat=NAN, p=NAN,
               in_favour=int(sum((x > 0) if HIGHER_IS_BETTER else (x < 0) for x in d)))
    if n >= 2 and out["sd"] > 0:
        se = out["sd"] / math.sqrt(n); t = _st.t.ppf(0.5 + conf / 2, n - 1)
        out.update(se=se, t_stat=out["mean"] / se, lo=out["mean"] - t * se, hi=out["mean"] + t * se, p=float(2 * _st.t.sf(abs(out["mean"] / se), n - 1)))
    return out

def paired_compare(arm_a, arm_b, epochs=None, seeds=None):
    """a minus b. Only seeds where BOTH runs are finished and final_test has run are used."""
    rows = []
    for s in (SEEDS if seeds is None else seeds):
        ra, rb = _seed_row(arm_a, s, epochs), _seed_row(arm_b, s, epochs)
        if ra and rb and ra["test_done"] and rb["test_done"]:
            rows.append(dict(seed=s, raw_val=ra["raw_val"] - rb["raw_val"], ema_val=ra["ema_val"] - rb["ema_val"], raw_test=ra["raw_test"] - rb["raw_test"], ema_test=ra["ema_test"] - rb["ema_test"]))
    return pd.DataFrame(rows)

def report_pair(arm_a="PairHGT", arm_b="GPS_ema", epochs=None, seeds=None, out_dir=None):
    d = paired_compare(arm_a, arm_b, epochs, seeds)
    print(f"\n=== {REPORT_NAME[arm_a]}  minus  {REPORT_NAME[arm_b]}   ({DATASET}, {METRIC_LABEL}, {DIRECTION}; matched seeds) ===")
    if not HIGHER_IS_BETTER:
        print(f"  {METRIC_LABEL} is lower-is-better: a NEGATIVE difference means {REPORT_NAME[arm_a]} is better.")
    if not len(d):
        print("  no matched finished seeds with a final test result yet"); return None
    print(d.round(4).to_string(index=False))
    res = {}
    for k, label in (("raw_val", f"validation {METRIC_LABEL}, raw"), ("ema_val", f"validation {METRIC_LABEL}, EMA"), ("raw_test", f"test {METRIC_LABEL}, raw vs raw"), ("ema_test", f"test {METRIC_LABEL}, EMA vs EMA")):
        r = paired_stats(d[k]); res[k] = r
        ci = (f" | 95% t-interval [{r['lo']:+.4f}, {r['hi']:+.4f}] (n={r['n']}, df={r['n'] - 1}, t={r['t_stat']:.2f}, p={r['p']:.3f})" if r["n"] >= 3
              else f" | n={r['n']}: fewer than 3 matched seeds, direction only, no interval")
        print(f"  {label:26s}: mean {r['mean']:+.4f}, sample SD {r['sd']:.4f}, per-seed {[round(x, 4) for x in r['diffs']]}, seeds in favour of {REPORT_NAME[arm_a]}: {r['in_favour']}/{r['n']}{ci}")
    od = Path(out_dir or CONF_OUT_DIR)
    d.to_csv(od / f"paired_{arm_a}_minus_{arm_b}_ep{GPS_EPOCHS}.csv", index=False)
    atomic_json_dump(_clean(dict(dataset=DATASET, metric=METRIC, higher_is_better=HIGHER_IS_BETTER, a=arm_a, b=arm_b, per_seed=d.to_dict("records"), stats=res)),
                     od / f"paired_{arm_a}_minus_{arm_b}_ep{GPS_EPOCHS}.json")
    print("  Reading: interpret with the interval and the number of seeds in favour, not with a threshold. 'Significant' only for a stated test.")
    return res

def gps_sanity_line(seeds=None):
    """Our GPS raw-weight test mean and SD next to the published GPS number; flagged if the gap exceeds 2 published SDs (then the port is suspect, not the published number)."""
    df = per_seed_table("GPS_ema", seeds=seeds)
    d = df[df.test_done] if len(df) else df
    if not len(d):
        print("GPS sanity line: no finished GPS + EMA seeds yet"); return None
    m, sd = float(d.raw_test.mean()), sample_sd(d.raw_test)
    gap = m - PUBLISHED["mean"]
    flag = abs(gap) > 2 * PUBLISHED["sd"]
    print(f"GPS sanity line ({DATASET}, raw weights, {len(d)} seed(s)): ours {m:.4f} ± {sd:.4f} vs published {PUBLISHED['mean']:.4f} ± {PUBLISHED['sd']:.4f} "
          f"({PUBLISHED['n_seeds']} seeds): gap {gap:+.4f} = {gap / PUBLISHED['sd']:+.2f} published SDs" + ("  ** FLAG: more than 2 published SDs, check the port **" if flag else "  (within 2 published SDs)"))
    return dict(mean=m, sd=sd, n=len(d), gap=gap, gap_in_published_sd=gap / PUBLISHED["sd"], flag=bool(flag))

def detectable_difference_paired(sd, n, power=0.8, alpha=0.05):
    """Smallest true mean difference detectable with `power` by a two-sided paired t-test on n seeds (df n - 1), per-seed SD of the differences `sd` (planning figure, not a result)."""
    df_ = n - 1; tc = _st.t.ppf(1 - alpha / 2, df_)
    def pw(dl):
        nc = dl / (sd / math.sqrt(n))
        p = 1 - _st.nct.cdf(tc, df_, nc) + _st.nct.cdf(-tc, df_, nc)
        return 1.0 if p != p else float(p)          # nct.cdf returns NaN far in the tail (large noncentrality, few df), where the power is 1
    lo, hi = 0.0, 20 * sd                           # power rises with the true difference, so bisection finds the 80% point
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if pw(mid) < power else (lo, mid)
    return float(hi)

PRIMARY = report_pair("PairHGT", "GPS_ema")
SANITY = gps_sanity_line()
if PRIMARY and PRIMARY["ema_test"]["n"] >= 3 and PRIMARY["ema_test"]["sd"] > 0:
    _sd = PRIMARY["ema_test"]["sd"]
    print(f"\nPlanning (80% power, alpha 0.05, paired t, observed SD of the EMA test differences {_sd:.4f}): smallest detectable true difference "
          + ", ".join(f"n={n}: {detectable_difference_paired(_sd, n):.4f}" for n in (3, 5, 10, 20)))
