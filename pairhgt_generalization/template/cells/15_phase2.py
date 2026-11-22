# --- Phase 2: the seeds. prereg.json is written first; every seed is trained on VALIDATION only, then final_test evaluates the test split once. ---
RESULTS = {}
if RUN_FULL and DEBUG_OK:
    restore_checkpoints()
    PREREG = write_prereg()
    loaders = make_loaders(train_ds, val_ds, test_ds)
    for i, seed in enumerate([s for s in SEEDS if RUN_SEEDS_NOW is None or s in RUN_SEEDS_NOW]):
        if time_left() < 300:
            print("Time budget used up; rerun this cell to continue.")
            break
        RESULTS[seed] = run_seed(seed, loaders, CFG, seed_dir(seed), deadline=DEADLINE, val_idx=VAL_IDX, test_idx=TEST_IDX)
        if RESULTS[seed]["status"] == "paused_time_budget":
            break
        if RESULTS[seed]["status"] == "finished":
            final_test(seed, loaders, CFG, seed_dir(seed), val_idx=VAL_IDX, test_idx=TEST_IDX)     # the first and only look at the test split for this seed
elif not RUN_FULL:
    print("DEBUG_ONLY is True: full run skipped. Set DEBUG_ONLY = False in the settings cell for the real run.")
