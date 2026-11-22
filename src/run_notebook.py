"""Run a notebook headlessly: stream cell output to a log, save the notebook after every cell.

Usage (from ~/thesis):
    python src/run_notebook.py IN.ipynb OUT.ipynb LOGFILE [--kernel thesis]
"""
import argparse
import os
import re
import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError

ANSI = re.compile(r"\x1b\[[0-9;]*m")


class StreamingClient(NotebookClient):
    def __init__(self, nb, log, out_path, **kwargs):
        super().__init__(nb, **kwargs)
        self.logfile, self.out_path = log, Path(out_path)
        self.on_cell_start = self.cell_started
        self.on_cell_executed = self.cell_executed

    def write(self, text):
        text = ANSI.sub("", text)
        self.logfile.write(text)
        self.logfile.flush()
        try:  # also show it on screen when run in a terminal or tmux
            sys.stdout.write(text)
            sys.stdout.flush()
        except (OSError, ValueError):
            pass

    def save(self):
        tmp = self.out_path.with_name(self.out_path.name + ".tmp")
        nbformat.write(self.nb, tmp)
        os.replace(tmp, self.out_path)

    def cell_started(self, cell, cell_index, **_):
        if cell.cell_type == "code":
            self.write(f"\n===== cell {cell_index} started {time.strftime('%Y-%m-%d %H:%M:%S')} =====\n")

    def cell_executed(self, cell, cell_index, **_):
        self.save()

    def output(self, outs, msg, display_id, cell_index):
        kind, content = msg["msg_type"], msg["content"]
        if kind == "stream":
            self.write(content["text"])
        elif kind == "error":
            self.write("\n".join(content["traceback"]) + "\n")
        return super().output(outs, msg, display_id, cell_index)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("notebook")
    parser.add_argument("output")
    parser.add_argument("log")
    parser.add_argument("--kernel", default="thesis")
    args = parser.parse_args()

    nb = nbformat.read(args.notebook, as_version=4)
    Path(args.log).parent.mkdir(parents=True, exist_ok=True)
    with open(args.log, "a", encoding="utf-8") as log:
        client = StreamingClient(nb, log, args.output, kernel_name=args.kernel, timeout=None,
                                 resources={"metadata": {"path": str(Path(args.notebook).resolve().parent)}})
        client.write(f"\n##### {args.notebook} started {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        try:
            client.execute()
        except CellExecutionError:
            client.write("\n##### STOPPED: a cell raised an error (see traceback above)\n")
            return 1
        finally:
            client.save()
        client.write(f"\n##### finished {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
