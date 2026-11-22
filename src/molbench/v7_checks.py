"""Executable V7 checks; CPU data fixtures are distinct from tensor execution."""
from __future__ import annotations
import contextlib
import io
import os
from pathlib import Path
import tempfile
import numpy as np
from .configs import MODEL_SETTINGS, dataset_candidates
from .schedules import learning_rate_factor
from .policy import schedule_policy, should_stop


def config_checks():
    count = 0
    for name in MODEL_SETTINGS:
        for dataset in ("ogbg-molhiv", "ogbg-molpcba"):
            a, b = dataset_candidates(name, dataset)
            for config in (a, b):
                policy = schedule_policy(config)
                assert config["amp"] is False
                assert config["patience"] >= config["max_epochs"] / 3
                curve = [learning_rate_factor(i, config) * config["lr"] for i in range(config["max_epochs"])]
                assert np.isfinite(curve).all() and min(curve) > 0
                assert np.isclose(curve[config["cosine_t_max"]], config["eta_min"])
                assert all(np.isclose(x, config["eta_min"]) for x in curve[config["cosine_t_max"]:])
                assert not should_stop(config["min_epochs"]-1, 9999, policy)
                assert should_stop(config["min_epochs"], config["patience"], policy)
                assert should_stop(config["max_epochs"], 0, policy)
                count += 1
            assert a["pos_weight"] == "none" and a["rank_weight"] == 0
            if dataset == "ogbg-molpcba":
                assert a["max_epochs"] == 300 and b["lr"] == a["lr"] / 2
                assert b["rank_weight"] == 0 and b["pos_weight"] == "none"
    return {"candidate_configs": count, "fp32_schedules_losses": "passed"}


def restore_source_checks():
    from .session_restore import discover_roots, restore_outputs, verify_restore, atomic_json
    saved_env = {k: os.environ.get(k) for k in ("MOLBENCH_RESTORE_REPORT", "MOLBENCH_REQUIRE_RESTORE")}
    try:
        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()):
            base = Path(temp)
            inputs = base / "input"
            full = inputs / "full/molbench_results"
            compact = inputs / "compact/molbench_results"
            full.mkdir(parents=True)
            compact.mkdir(parents=True)
            atomic_json(compact / "EXPORT_MANIFEST.json", {"resumable": False})
            roots = discover_roots(inputs, [full])
            assert roots["molbench_results"] == [full]
            assert discover_roots(inputs, [])["molbench_results"] == [full]
            # A corrupt irrelevant run must be ignored by a fresh experiment.
            old = full / "ogbg-molhiv/g01_bondgate_jk/old/seed_28"
            atomic_json(old / "run.json", {"old_unwanted": True})
            work = base / "fresh"
            receipt = verify_restore(restore_outputs(work, inputs, [full], "fresh"), work)
            assert receipt["runs"] == [] and not list((work / "molbench_results").rglob("run.json"))
            # Analysis accepts a compact export, without deserializing weights.
            work = base / "analysis"
            verify_restore(restore_outputs(work, inputs, [compact], "analysis"), work)
    finally:
        for key, value in saved_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    return "passed: explicit roots exclusive, compact exports excluded from resume, fresh weights, analysis without weights"


def alignment_fixture_checks():
    from .pipeline_audit import same_graph
    from .results import aligned
    graph = dict(x=np.array([[1, 2], [3, 4]]), edge=np.array([[0, 1], [1, 0]]), bond=np.array([[1], [1]]))
    official = dict(node_feat=graph["x"].copy(), edge_index=graph["edge"].T.copy(),
                    edge_feat=graph["bond"].copy(), num_nodes=2)
    same_graph(graph, official, 7)
    bad = dict(official, node_feat=official["node_feat"][::-1])
    try:
        same_graph(graph, bad, 7)
    except ValueError:
        pass
    else:
        raise AssertionError("Wrong molecule features were accepted")
    a = dict(dataset_index=np.array([9, 2]), y_true=np.array([[1., np.nan], [0., 1.]]), y_pred=np.ones((2, 2)))
    aligned([a, a])
    try:
        aligned([a, dict(a, dataset_index=a["dataset_index"][::-1])])
    except ValueError:
        pass
    else:
        raise AssertionError("Wrong prediction-to-molecule order was accepted")
    return "passed: graph corruption and swapped prediction IDs rejected"


def selection_scope_checks():
    import sys
    import types
    from unittest import mock
    from . import results
    from .common import SCHEMA, digest, json_write, local_metrics
    module = types.ModuleType("molbench.models")
    module.GNN_MODELS, module.ML_MODELS, module.NN_MODELS = tuple(MODEL_SETTINGS), (), ()
    model = "g01_bondgate_jk"
    with tempfile.TemporaryDirectory() as temp, mock.patch.dict(sys.modules, {"molbench.models": module}):
        root = Path(temp)
        configs = [dict(model=model, ablation="none", fixture=i) for i in (0, 1)]
        plan = []
        for cfg in configs:
            for seed in (28, 87, 11):
                plan.append(dict(dataset="ogbg-molhiv", config=cfg, seed=seed))
        plan.append(dict(dataset="ogbg-molhiv", config=dict(model="g02_moment_router"), seed=28))
        json_write(root / "_plans/fixture.json", plan)
        for cfg in configs:
            for seed in (28, 87, 11):
                path = root / "ogbg-molhiv" / model / digest(cfg)[:16] / f"seed_{seed}"
                json_write(path / "run.json", dict(schema=SCHEMA, dataset="ogbg-molhiv", model=model,
                    seed=seed, config=cfg, config_sha256=digest(cfg)))
                json_write(path / "status.json", dict(status="complete", epochs_completed=3))
                json_write(path / "valid_metrics.json", dict(primary=.75 - cfg["fixture"]*.1))
                np.savez_compressed(path / "valid_predictions.npz", dataset_index=np.arange(4),
                    y_true=np.array([[0.], [1.], [0.], [1.]]), y_pred=np.array([[.1], [.8], [.3], [.6]]))
        chosen = results.selected_models(root, "ogbg-molhiv", model_scope=[model])
        assert list(chosen) == [model] and len(chosen[model]) == 3
        assert chosen[model][0]["config"] == configs[0]
        incomplete = root / "ogbg-molhiv" / model / digest(configs[1])[:16] / "seed_11/status.json"
        json_write(incomplete, {"status": "paused"})
        try:
            results.selected_models(root, "ogbg-molhiv", model_scope=[model])
        except RuntimeError:
            pass
        else:
            raise AssertionError("Incomplete alternate candidate was silently ignored")
        json_write(incomplete, {"status": "complete"})
        with mock.patch.object(results, "evaluate", side_effect=lambda d, y, p: dict(primary=local_metrics(y,p)["rocauc"])):
            lock = results.freeze_experiment(root, "ogbg-molhiv", model_scope=[model])
        assert list(lock["selected"]) == [model]
        try:
            results.freeze_experiment(root, "ogbg-molhiv", model_scope=["g02_moment_router"])
        except ValueError:
            pass
        else:
            raise AssertionError("Frozen model scope was changed")
    return "passed: selected subset allowed; all its candidates/seeds required; frozen scope immutable"


def reference_batch_checks():
    import ast
    from .data import graph_batches
    node = next(n for n in ast.parse(Path(__file__).with_name("train.py").read_text()).body
                if isinstance(n, ast.FunctionDef) and n.name == "batches_for")
    scope = dict(np=np, GNN_MODELS=("ref_gin_virtual",), graph_batches=graph_batches)
    exec(compile(ast.Module(body=[node], type_ignores=[]), "actual batches_for", "exec"), scope)
    for count in (2, 31, 32, 33, 64, 65, 97):
        cfg = dict(model="ref_gin_virtual", batch_size=32)
        batches = scope["batches_for"](None, np.arange(count), cfg, 28, 0)
        assert min(map(len, batches)) >= 2
        assert np.array_equal(np.sort(np.concatenate(batches)), np.arange(count))
    return "passed: official-control batches retain each molecule once, including singleton remainders"


def tensor_checks(models, datasets):
    import torch
    from .models import make_model, masked_loss
    from .data import collate
    from .selftest import ToyCache, synthetic_graph
    from .train import predict
    selected = [name for name in (MODEL_SETTINGS if models is None else models) if name in MODEL_SETTINGS]
    reports = []
    torch.manual_seed(28)
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        for dataset in datasets:
            tasks = 1 if dataset == "ogbg-molhiv" else 128
            for name in selected:
                for cfg in dataset_candidates(name, dataset):
                    cache = ToyCache([synthetic_graph(4, 1), synthetic_graph(7, 2), synthetic_graph(11, 3)])
                    batch = collate(cache, np.array([0, 1, 2]))
                    model = make_model(cfg, tasks)
                    output = model(batch)
                    labels = torch.zeros(3, tasks)
                    labels[0] = 1
                    if tasks > 1:
                        labels[1, 1:] = float("nan")
                    loss = masked_loss(output, labels, rank_weight=cfg["rank_weight"])
                    loss.backward()
                    assert output.shape == (3, tasks) and torch.isfinite(output).all()
                    assert torch.isfinite(loss)
                    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
                    # Use the actual prediction path on a deliberately reordered list.
                    cache.counts = np.array([4, 7, 11])
                    cache.meta = {"n": 3, "tasks": tasks}
                    model.eval()
                    order = np.array([2, 0, 1])
                    ordered = predict(model, cache, order, cfg, torch.device("cpu"))
                    reference = predict(model, cache, np.arange(3), cfg, torch.device("cpu"))
                    assert np.allclose(ordered, reference[order], rtol=2e-4, atol=2e-5)
                    reports.append(dict(dataset=dataset, model=name, candidate=cfg["candidate"],
                                        dimensions="actual configured width/depth", status="passed", device="CPU"))
                    del model, output, loss, batch
    finally:
        torch.set_num_threads(old_threads)
    return reports


def run(models=None, datasets=("ogbg-molhiv", "ogbg-molpcba"), require_torch=True):
    report = dict(configs=config_checks(), restore=restore_source_checks(), alignment=alignment_fixture_checks(),
                  selection=selection_scope_checks(), reference_batches=reference_batch_checks())
    if require_torch:
        report["tensor_checks"] = tensor_checks(models, datasets)
    else:
        report["tensor_checks"] = "NOT EXECUTED: explicitly requested CPU/stdlib-only checks"
    return report
