import json
import sys

from .common import BudgetExpired


def main():
    job = json.load(sys.stdin)
    action, seconds = job["action"], job["seconds"]
    if action == "prepare":
        from .data import prepare
        prepare(job["dataset"], job["cache_root"], job["download_root"], seconds)
    elif action == "audit":
        from .pipeline_audit import audit
        audit(job["dataset"], job["cache_root"], job["download_root"], seconds)
    elif action == "preflight":
        from .acceptance import hardware_preflight
        hardware_preflight(job, seconds)
    elif action == "train":
        from .ml import ML_MODELS, train
        from .train import neural_train
        result = (train if job["config"]["model"] in ML_MODELS else neural_train)(job, seconds)
        if result == "paused":
            raise BudgetExpired("Cooperative training pause")
    elif action == "test":
        from .results import test_locked_run
        test_locked_run(job["run_path"], job["cache_root"], seconds)
    else:
        raise ValueError(f"Unknown action: {action}")


if __name__ == "__main__":
    try:
        main()
    except BudgetExpired:
        print("Budget reached; resume with the saved cache/checkpoints.", flush=True)
        sys.exit(75)

