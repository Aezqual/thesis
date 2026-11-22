"""Run the PairHGT notebook once: one arm, one seed, one time budget, streaming its output to a log.

The notebook (~/thesis/pairhgt/ConfirmatoryPhase-Arm-PairHGT.ipynb) is executed as it is, in the `thesis`
kernel. Only five run settings in its settings cell change, each with an exact one-line replacement:
ARM, RUN_SEEDS_NOW, TIME_BUDGET_MINUTES, DEBUG_ONLY, RUN_DEBUG_FIRST. None of them is in the notebook's
frozen configuration (prereg.json / config hash). The executed notebook, with all outputs, is saved.

usage: python -u pairhgt_turn.py --arm PairHGT --seed 101 --minutes 360 --log LOG --out-nb OUT.ipynb [--debug]
exit: 0 notebook ran to the end, 1 a cell failed, 2 the kernel died, 3 stopped by a signal
"""
from __future__ import annotations

import argparse
import os
import re
import signal
import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError, DeadKernelError

NOTEBOOK = Path.home() / "thesis/pairhgt/ConfirmatoryPhase-Arm-PairHGT.ipynb"
ARMS = ("GPS_ema", "PairHGT", "A_nogate_notrip", "A_gateonly_nobias")
SEEDS = (101, 202, 323, 432, 543)
ANSI = re.compile(r"\x1b\[[0-9;]*m")


def set_value(src: str, name: str, value: str) -> str:
    """Replace the value of a top-level `NAME = ...` line, keeping its comment; exactly one match."""
    new, n = re.subn(rf"^{name} = [^#\n]*?(?=\s*#|$)", f"{name} = {value}", src, count=0, flags=re.M)
    if n != 1:
        raise SystemExit(f"setting {name}: {n} matches in the settings cell (expected 1)")
    return new


class StreamingClient(NotebookClient):
    stream_log = None  # (NotebookClient.log is its logger)

    def output(self, outs, msg, display_id, cell_index):
        kind, content = msg["msg_type"], msg["content"]
        text = ""
        if kind == "stream":
            text = content.get("text", "")
        elif kind == "error":
            text = ANSI.sub("", "\n".join(content.get("traceback", []))) + "\n"
        elif kind in ("execute_result", "display_data"):
            plain = content.get("data", {}).get("text/plain")
            text = (plain + "\n") if plain and "Figure" not in plain else ""
        if text and self.stream_log:
            self.stream_log.write(text)
            self.stream_log.flush()
        return super().output(outs, msg, display_id, cell_index)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--arm", required=True, choices=ARMS)
    p.add_argument("--seed", required=True, type=int, choices=SEEDS)
    p.add_argument("--minutes", required=True, type=int)
    p.add_argument("--log", required=True, type=Path)
    p.add_argument("--out-nb", required=True, type=Path)
    p.add_argument("--debug", action="store_true", help="debug cell only (unit tests, smoke run, cost probe)")
    a = p.parse_args()

    nb = nbformat.read(NOTEBOOK, as_version=4)
    src = "".join(nb.cells[1].source)
    src = set_value(src, "ARM", f'"{a.arm}"')
    src = set_value(src, "RUN_SEEDS_NOW", f"[{a.seed}]")
    src = set_value(src, "TIME_BUDGET_MINUTES", str(a.minutes))
    src = set_value(src, "DEBUG_ONLY", str(a.debug))
    src = set_value(src, "RUN_DEBUG_FIRST", str(a.debug))
    nb.cells[1].source = src

    a.log.parent.mkdir(parents=True, exist_ok=True)
    a.out_nb.parent.mkdir(parents=True, exist_ok=True)
    log = open(a.log, "a", buffering=1)
    log.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} notebook turn: arm {a.arm}, seed {a.seed}, "
              f"budget {a.minutes} min{', DEBUG ONLY' if a.debug else ''} =====\n")
    client = StreamingClient(nb, kernel_name="thesis", timeout=None, allow_errors=False,
                             resources={"metadata": {"path": str(NOTEBOOK.parent)}},
                             on_cell_start=lambda cell, cell_index: log.write(f"--- cell {cell_index} ---\n") if cell.cell_type == "code" else None)
    client.stream_log = log

    def stop(signum, frame):
        log.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} stopped by signal {signum} =====\n")
        try:
            pid = client.km.provisioner.pid if client.km and client.km.provisioner else None
            if pid:
                os.kill(pid, signal.SIGTERM)
        except Exception:
            pass
        try:
            nbformat.write(client.nb, a.out_nb)
        finally:
            os._exit(3)

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    code = 0
    try:
        client.execute()
    except CellExecutionError:
        code = 1
    except DeadKernelError:
        log.write("\n===== the kernel died (out of memory?) =====\n")
        code = 2
    except Exception:
        import traceback
        log.write("\n===== runner error =====\n" + traceback.format_exc())
        code = 1
    finally:
        nbformat.write(client.nb, a.out_nb)
        log.write(f"===== {time.strftime('%Y-%m-%d %H:%M:%S')} notebook turn ended (exit {code}); "
                  f"executed notebook: {a.out_nb} =====\n")
        log.close()
    return code


if __name__ == "__main__":
    sys.exit(main())
