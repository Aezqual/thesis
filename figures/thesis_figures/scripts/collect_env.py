"""Environment record for the PairHGT thesis (task section 6). Writes thesis_figures/environment/.

Collects, on this machine: hardware, OS, Python and package versions, pip freeze, conda list, nvidia-smi and nvidia-smi -q;
and, from the run folders (read only): the environment recorded in every progress.json, the frozen settings of every
prereg.json, the GPU hours, and the operating conditions during the runs (power limit, fan, duty-cycle cooler, other jobs),
read from the lab rotation's logs when they exist. The run records are the source for the thesis; this machine's data only
describes where the figures were made (here the same machine, see environment.md).

Privacy: user name, host name and home path are replaced by <user>, <host>, <home> in every file; GPU serial numbers and
UUIDs are masked. Does not use the GPU (nvidia-smi queries only; torch's CUDA check goes through NVML).

usage: python collect_env.py --base BASE
"""
from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_NVML_BASED_CUDA_CHECK", "1")    # torch.cuda.is_available() without creating a CUDA context

import argparse  # noqa: E402
import datetime as dt  # noqa: E402
import gzip  # noqa: E402
import importlib.metadata as md  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import re  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import runs as R  # noqa: E402

FMT = "%Y-%m-%d %H:%M:%S"


def sh(cmd: list[str], timeout: int = 120) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout).stdout
    except Exception as e:  # noqa: BLE001
        return f"(not available: {e})"


def mask_ids(text: str) -> str:
    text = re.sub(r"(Serial Number\s*:\s*)\S+", r"\1<masked>", text)
    text = re.sub(r"(GPU UUID\s*:\s*)\S+", r"\1<masked>", text)
    return re.sub(r"GPU-[0-9a-f]{8}-[0-9a-f-]{27}", "GPU-<masked>", text)


def ver(dist: str) -> str:
    try:
        return md.version(dist)
    except md.PackageNotFoundError:
        return "not installed"


# ============================================================================================ this machine
def hardware(base: Path) -> dict:
    cpu = {}
    info = Path("/proc/cpuinfo").read_text() if Path("/proc/cpuinfo").exists() else ""
    names = re.findall(r"^model name\s*:\s*(.+)$", info, re.M)
    cores = set(zip(re.findall(r"^physical id\s*:\s*(\d+)", info, re.M), re.findall(r"^core id\s*:\s*(\d+)", info, re.M)))
    lscpu = sh(["lscpu"])
    get = lambda k: (re.search(rf"^{re.escape(k)}:\s*(.+)$", lscpu, re.M) or [None, None])[1]  # noqa: E731
    cpu = dict(model=names[0].strip() if names else platform.processor(), physical_cores=len(cores) or None, logical_cores=os.cpu_count(),
               max_mhz=get("CPU max MHz"), min_mhz=get("CPU min MHz"),
               base_clock_note="base clock as stated in the model name, if any; lscpu gives the max and min frequency")
    mem = Path("/proc/meminfo").read_text() if Path("/proc/meminfo").exists() else ""
    kb = lambda k: int((re.search(rf"^{k}:\s*(\d+)", mem, re.M) or [0, 0])[1])  # noqa: E731
    ram = dict(total_gb=round(kb("MemTotal") / 2**20, 1), swap_gb=round(kb("SwapTotal") / 2**20, 1))
    q = sh(["nvidia-smi", "--query-gpu=index,name,memory.total,compute_cap,driver_version,power.limit,power.default_limit,power.max_limit,"
            "fan.speed,persistence_mode,pcie.link.gen.max,pcie.link.width.max", "--format=csv,noheader"])
    keys = ["index", "name", "memory_total", "compute_capability", "driver", "power_limit", "power_default_limit", "power_max_limit",
            "fan_speed_now", "persistence_mode", "pcie_gen_max", "pcie_width_max"]
    gpus = [dict(zip(keys, [x.strip() for x in line.split(",")])) for line in q.strip().splitlines() if line.count(",") >= 5]
    du = shutil.disk_usage(base)
    df = sh(["df", "--output=source,fstype", str(base)]).strip().splitlines()
    src, fstype = (df[-1].split() + ["", ""])[:2] if len(df) > 1 else ("", "")
    disk = dict(filesystem=fstype, total_gb=round(du.total / 2**30), free_gb=round(du.free / 2**30))
    if src.startswith("/dev/"):
        parent = sh(["lsblk", "-no", "PKNAME", src]).strip().splitlines()
        dev = parent[0] if parent and parent[0] else Path(src).name
        rota = sh(["lsblk", "-dno", "ROTA,TRAN,MODEL", f"/dev/{dev}"]).strip()
        if rota:
            parts = rota.split(None, 2)
            disk.update(type=("HDD (rotational)" if parts[0] == "1" else "SSD (non-rotational)"), transport=parts[1] if len(parts) > 1 else "",
                        model=parts[2] if len(parts) > 2 else "")
    return dict(cpu=cpu, ram=ram, gpus=gpus, disk_of_base_folder=disk)


def system() -> dict:
    osr = Path("/etc/os-release").read_text() if Path("/etc/os-release").exists() else ""
    pretty = (re.search(r'^PRETTY_NAME="?([^"\n]+)', osr, re.M) or [None, platform.system()])[1]
    return dict(os=pretty, kernel=platform.release(), platform=platform.platform(), machine=platform.machine())


def cudnn_str(v) -> str:
    return f"{v // 10000}.{(v % 10000) // 100}.{v % 100}" if isinstance(v, int) else str(v)


def software() -> dict:
    import torch
    prefix = Path(sys.prefix)
    kind = "conda environment" if (prefix / "conda-meta").exists() else ("venv" if sys.prefix != sys.base_prefix else "system Python")
    out = dict(python=platform.python_version(), python_kind=kind, python_executable=sys.executable, env_name=prefix.name,
               torch=torch.__version__, torch_cuda_runtime=torch.version.cuda, cudnn=cudnn_str(torch.backends.cudnn.version()),
               cuda_available=bool(torch.cuda.is_available()), cuda_check="NVML based (no CUDA context created)",
               cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES", "(not set)"),
               torch_tf32_note="the notebook sets torch.backends.cuda.matmul.allow_tf32 = True and cudnn.allow_tf32 = True on the GPU")
    for name, dist in (("torch_geometric", "torch_geometric"), ("ogb", "ogb"), ("rdkit", "rdkit"), ("numpy", "numpy"), ("scipy", "scipy"),
                       ("scikit_learn", "scikit-learn"), ("pandas", "pandas"), ("matplotlib", "matplotlib"), ("tqdm", "tqdm")):
        out[name] = ver(dist)
    return out


# ============================================================================================ run records
def run_records(base: Path) -> dict:
    runs = R.load_runs(base)
    rows = []
    for (arm, seed), r in sorted(runs.items(), key=lambda kv: (R.ARMS.index(kv[0][0]), kv[0][1])):
        p = r.prog
        h = r.hist
        rows.append(dict(arm=arm, seed=seed, env=p.get("env"), resumes=p.get("resumes", []), notebook_version=p.get("notebook_version"),
                         protocol=p.get("protocol"), config_hash=p.get("config_hash"), exec_settings=p.get("exec_settings"), ema_decay=p.get("ema_decay"),
                         params=p.get("params"), epochs=p.get("epochs_done"), gpu_hours=float(np.nansum(R.nanify(h["seconds"]))) / 3600,
                         max_temp_c=int(np.nanmax(R.nanify(h["max_temp_c"]))), median_temp_c=float(np.nanmedian(R.nanify(h["max_temp_c"]))),
                         first_checkpoint=p["final"]["raw"]["checkpoint"], test_evaluated_at=p["final"].get("test_evaluated_at"),
                         updated=p.get("updated")))
    preregs = {arm: R.prereg(base, arm) for arm in R.ARMS}
    return dict(runs=rows, preregs=preregs, total_gpu_hours=sum(x["gpu_hours"] for x in rows))


def same_machine(rec: dict, sw: dict, hw: dict, base: Path) -> tuple[bool, list[str]]:
    reasons = []
    gpus_run = {x["env"]["gpu"] for x in rec["runs"]} | {r["gpu"] for x in rec["runs"] for r in x["resumes"]}
    gpu_here = {g["name"] for g in hw["gpus"]}
    plats = {x["env"]["platform"] for x in rec["runs"]}
    paths_ok = all(str(x["first_checkpoint"]).startswith(str(base)) for x in rec["runs"])
    reasons.append(f"GPU in the run records {sorted(gpus_run)}; here {sorted(gpu_here)}")
    reasons.append(f"platform in the run records {sorted(plats)}; here {platform.platform()}")
    reasons.append(f"torch in the run records {sorted({x['env']['torch'] for x in rec['runs']})}; here {sw['torch']}")
    reasons.append(f"checkpoint paths recorded in `final` lie under this base folder: {paths_ok}")
    ok = gpus_run <= gpu_here and plats == {platform.platform()} and paths_ok
    return ok, reasons


# ============================================================================================ operating conditions
def operating_conditions(base: Path, rec: dict, hw: dict) -> list[str]:
    lab = base.parent / "lab_runs"
    notes = []
    rot = (lab / "rotation.log").read_text() if (lab / "rotation.log").exists() else ""
    cool = (lab / "gpu_cooler.log").read_text() if (lab / "gpu_cooler.log").exists() else ""
    gps101 = next(x for x in rec["runs"] if x["arm"] == "GPS_ema" and x["seed"] == 101)
    runs = R.load_runs(base)
    # power limit and fan: set by labrun/gpu_root_setup.sh on 2026-11-10 (power 120 W, fan 90 % at 16:11, then fan 80 % at 16:14)
    change = dt.datetime(2026, 11, 10, 16, 11)
    t0 = dt.datetime.strptime(R.prereg(base, "GPS_ema")["written"], FMT)
    ends = [t0 + dt.timedelta(seconds=float(s)) for s in np.cumsum(R.nanify(runs[("GPS_ema", 101)].hist["seconds"]))]
    last_before = max(i + 1 for i, e in enumerate(ends) if e <= change)
    default = hw["gpus"][0]["power_default_limit"] if hw["gpus"] else "the default"
    notes.append(f"Power limit: {default} (the board default) until about 2026-11-10 16:11, then 120 W for the rest of the study "
                 f"(set with `nvidia-smi -pl`, kept across reboots by a boot service). Only GPS + EMA seed 101 is affected: its epochs 1 to "
                 f"{last_before} ran at the default limit, epoch {last_before + 1} spans the change, and epochs {last_before + 2} to 100 ran at 120 W "
                 "(epoch ends estimated from the prereg.json time and the recorded epoch durations). All other 19 runs ran at 120 W throughout.")
    notes.append("GPU fan: automatic control until 2026-11-10 16:11, fixed at 90 % from 16:11 and at 80 % from 16:14 onwards (all runs except the "
                 "first 53 epochs of GPS + EMA seed 101).")
    paused = [ln for ln in cool.splitlines() if re.search(r"paused ([1-9]\d*)% of the last minute", ln)]
    starts = re.findall(r"^(\S+ \S+) cooler started \(pid \d+\): target (\d+) C", cool, re.M)
    if cool:
        first, last = (paused[0][:19], paused[-1][:19]) if paused else ("", "")
        hit = []
        if paused:
            p0 = dt.datetime.strptime(first, FMT) - dt.timedelta(seconds=60)      # each log line covers the minute before it
            p1 = dt.datetime.strptime(last, FMT)
            starts_ep = [t0] + ends[:-1]
            hit = [k + 1 for k in range(len(ends)) if starts_ep[k] < p1 and ends[k] > p0]
        sec = R.nanify(runs[("GPS_ema", 101)].hist["seconds"])
        shares = [int(re.search(r"paused (\d+)%", ln).group(1)) for ln in paused]
        notes.append("Duty-cycle cooler (pauses the training process for a share of each second when the GPU is hot; labrun/gpu_cooler.py): "
                     + (f"a first version (target {starts[0][1]} C) paused training in {len(paused)} logged minutes between {first} and {last} "
                        f"({min(shares)} % to {max(shares)} % of each minute), during epochs {' and '.join(map(str, hit))} of GPS + EMA seed 101 "
                        f"(about {', '.join(f'{sec[k - 1]:.0f} s' for k in hit)}; the median epoch of that run took {np.nanmedian(sec):.0f} s); "
                        if paused else "")
                     + (f"from {starts[-1][0]} the cooler (cap {int(starts[-1][1]) + 1} C) ran for the rest of the study and never paused training "
                        "(0 % in every logged minute)." if starts else ""))
    m1 = re.search(r"^\[(\S+ \S+)\] conformer build started", rot, re.M)
    m2 = re.search(r"^\[(\S+ \S+)\] conformer build finished", rot, re.M)
    if m1 and m2:
        notes.append(f"Concurrent CPU job: a conformer build for another project (10 worker processes, lower CPU priority) ran from {m1.group(1)} to "
                     f"{m2.group(1)}, during all of GPS + EMA seed 101 and the first part of PairHGT seed 101. It used the CPU only.")
    turns = len(re.findall(r"turn \d+ of PairHGT notebook", rot))
    bf = len(re.findall(r"turn \d+ of BoundFormer", rot))
    notes.append(f"Scheduling: the runs were executed in 6-hour turns by a cron controller, one GPU job at a time ({turns} notebook turns, interleaved "
                 f"with {bf} turns of another project's training). A run that did not finish in its turn was saved and resumed in a later turn "
                 f"from its last completed epoch (see `resumes`): {sum(len(x['resumes']) for x in rec['runs'])} resumes over the 20 runs, "
                 "none for GPS + EMA. No two GPU jobs ran at the same time, so the recorded epoch times are single-job times.")
    temps = {a: [x["max_temp_c"] for x in rec["runs"] if x["arm"] == a] for a in R.ARMS}
    meds = {a: np.median([x["median_temp_c"] for x in rec["runs"] if x["arm"] == a]) for a in R.ARMS}
    notes.append("GPU temperature (highest per epoch, from `history.max_temp_c`): median of the run medians "
                 + ", ".join(f"{R.SHORT[a]} {meds[a]:.0f} C" for a in R.ARMS) + "; highest single epoch "
                 + ", ".join(f"{R.SHORT[a]} {max(temps[a])} C" for a in R.ARMS) + ".")
    return notes


# ============================================================================================ outputs
def boxed_setup_table(path: Path, hw: dict, sw: dict, sysi: dict, rec: dict, split: dict):
    pr = rec["preregs"]["PairHGT"]["frozen"]
    cfg = pr["config"]
    g = hw["gpus"][0] if hw["gpus"] else {}
    rows = [
        ("\\multicolumn{2}{@{}l}{\\textit{Hardware and software}}", None),
        ("GPU", f"{g.get('name', '')}, {g.get('memory_total', '')}, driver {g.get('driver', '')}; power limit 120 W (see text)"),
        ("CPU, RAM", f"{hw['cpu']['model']}, {hw['cpu']['physical_cores']} cores, {hw['cpu']['logical_cores']} threads; {hw['ram']['total_gb']} GB RAM"),
        ("Operating system", f"{sysi['os']}, kernel {sysi['kernel']}"),
        ("Software", f"Python {sw['python']}, PyTorch {sw['torch']} (CUDA {sw['torch_cuda_runtime']}, cuDNN {sw['cudnn']}), "
                     f"PyTorch Geometric {sw['torch_geometric']}, OGB {sw['ogb']}, RDKit {sw['rdkit']}"),
        ("Precision", "FP32 weights and activations; TF32 matrix products on the GPU"),
        ("\\multicolumn{2}{@{}l}{\\textit{Data}}", None),
        ("Dataset", f"ogbg-molpcba, {cfg['num_tasks']} binary tasks, scaffold split {split['train']:,} / {split['valid']:,} / {split['test']:,} molecules"),
        ("Metric", "macro AP over the tasks with both classes (OGB evaluator); test: 127 tasks"),
        ("\\multicolumn{2}{@{}l}{\\textit{Model}}", None),
        ("GPS backbone", f"{cfg['layers']} layers, width {cfg['dim_hidden']}, {cfg['n_heads']} heads, GatedGCN local layer, RWSE {cfg['rwse_steps']} steps, "
                         f"dropout {cfg['dropout']}, attention dropout {cfg['attn_dropout']}"),
        ("Pair channel", f"width {cfg['pair_dim']}, pair dropout {cfg['pair_dropout']}, shortest-path buckets 0 to {cfg['spd_max']} and farther"),
        ("Parameters", ", ".join(f"{R.SHORT[a]} {R.PARAMS[a]:,}" for a in R.ARMS)),
        ("\\multicolumn{2}{@{}l}{\\textit{Training}}", None),
        ("Epochs, batch size", f"{pr['epochs']} epochs, {cfg['batch_size']} molecules per batch"),
        ("Optimizer", f"AdamW, learning rate {cfg['base_lr']:g}, weight decay {cfg['weight_decay']:.5f}, gradient clipping {cfg['clip_grad_norm']}"),
        ("Schedule", f"linear warm-up over {cfg['warmup_epochs']} epochs, then cosine decay towards 0 over the remaining epochs, stepped per epoch"),
        ("Weight average", f"EMA decay {pr['ema_decay']} with warm-up min({pr['ema_decay']}, (1+n)/(10+n)), all float state incl. BatchNorm"),
        ("Checkpoint rule", "best validation AP, first epoch on ties; raw and EMA weights each on their own validation curve; test evaluated once per weight type"),
        ("Seeds", ", ".join(str(s) for s in rec["preregs"]["PairHGT"]["seeds"]) + " (same for every arm)"),
        ("GPU hours", f"{rec['total_gpu_hours']:.1f} h for the 20 runs (sum of all epoch times)"),
    ]
    L = ["% generated by scripts/collect_env.py; needs \\usepackage{booktabs}", r"\begin{table}[!htbp]", r"\centering", r"\fontsize{10}{12}\selectfont",
         r"\setlength{\tabcolsep}{5pt}", r"\caption[Experimental setup]{Experimental setup.}", r"\label{tab:setup}", r"\begin{tabular}{@{}lp{11.2cm}@{}}", r"\toprule",
         r"\textbf{Item} & \textbf{Setting} \tabularnewline", r"\midrule"]
    esc = lambda s: s.replace("%", r"\%").replace("_", r"\_").replace("&", r"\&")  # noqa: E731
    first = True
    for k, v in rows:
        if v is None:                                   # group heading: a rule before every group but the first
            if not first:
                L.append(r"\midrule")
            first = False
            L.append(k + r" \tabularnewline")
        else:
            L.append(rf"{esc(k)} & \raggedright {esc(v)} \tabularnewline")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    R.write_text(path, "\n".join(L))


def md_table(rows: list[list], header: list[str]) -> list[str]:
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--base")
    ap.add_argument("--setup-table-only", action="store_true",
                    help="rewrite only setup_table.tex from the saved environment.json (the record itself stays as written)")
    a = ap.parse_args()
    base = R.find_base(a.base)
    out = base / "thesis_figures" / "environment"
    out.mkdir(parents=True, exist_ok=True)
    if a.setup_table_only:
        env = json.loads((out / "environment.json").read_text())
        m = env["this_machine"]
        boxed_setup_table(out / "setup_table.tex", m["hardware"], m["software"], m["system"], env["run_records"], env["data_split"])
        print("setup_table.tex rewritten from environment.json written", env["written"])
        return 0
    hw, sysi, sw = hardware(base), system(), software()
    rec = run_records(base)
    same, why = same_machine(rec, sw, hw, base)
    split = {}
    for k in ("train", "valid", "test"):
        p = base / "data" / "ogb" / "ogbg_molpcba" / "split" / "scaffold" / f"{k}.csv.gz"
        split[k] = sum(1 for _ in gzip.open(p, "rt")) if p.exists() else 0
    notes = operating_conditions(base, rec, hw)
    # raw tool output
    pip = sh([sys.executable, "-m", "pip", "freeze"])
    R.write_text(out / "pip_freeze.txt", pip)
    conda_exe = os.environ.get("CONDA_EXE") or str(Path(sys.prefix).parents[1] / "bin" / "conda")
    conda = sh([conda_exe, "list", "-p", sys.prefix], timeout=300) if (Path(sys.prefix) / "conda-meta").exists() else "(not a conda environment)"
    R.write_text(out / "conda_list.txt", conda)
    smi = "$ nvidia-smi\n" + sh(["nvidia-smi"]) + "\n\n$ nvidia-smi -q\n" + sh(["nvidia-smi", "-q"])
    R.write_text(out / "nvidia_smi.txt", mask_ids(smi))
    # json
    env = dict(written=dt.datetime.now().strftime(FMT), this_machine=dict(hardware=hw, system=sysi, software=sw),
               runs_made_on_this_machine=same, evidence=why, run_records=rec, data_split=split, operating_conditions=notes,
               privacy="user name, host name and home path replaced by <user>, <host>, <home>; GPU serial numbers and UUIDs masked")
    R.write_text(out / "environment.json", json.dumps(env, indent=1, default=str))
    # markdown
    g = hw["gpus"]
    L = ["# Environment record", "", f"Written {env['written']} by `scripts/collect_env.py`.", "",
         ("**The runs were made on this machine.** " if same else "**The runs were made on another machine than this one.** The run records "
          "below are the source for the thesis; the data of this machine only describes where the figures were made. ") +
         "Evidence: " + "; ".join(why) + ".", "",
         "## This machine", "", *md_table([
             ["CPU", f"{hw['cpu']['model']}; {hw['cpu']['physical_cores']} physical cores, {hw['cpu']['logical_cores']} logical; max {hw['cpu']['max_mhz']} MHz, min {hw['cpu']['min_mhz']} MHz"],
             ["RAM", f"{hw['ram']['total_gb']} GB (swap {hw['ram']['swap_gb']} GB)"],
             *[[f"GPU {x['index']}", f"{x['name']}, {x['memory_total']}, compute capability {x['compute_capability']}, driver {x['driver']}, power limit "
                f"{x['power_limit']} (default {x['power_default_limit']}, max {x['power_max_limit']}), fan now {x['fan_speed_now']}, persistence {x['persistence_mode']}"] for x in g],
             ["Disk of the base folder", ", ".join(f"{k} {v}" for k, v in hw["disk_of_base_folder"].items())],
             ["OS", f"{sysi['os']}, kernel {sysi['kernel']} ({sysi['platform']})"],
             ["Python", f"{sw['python']} ({sw['python_kind']} `{sw['env_name']}`, {sw['python_executable']})"],
             ["PyTorch", f"{sw['torch']}, CUDA runtime {sw['torch_cuda_runtime']}, cuDNN {sw['cudnn']}, CUDA available {sw['cuda_available']} ({sw['cuda_check']}; CUDA_VISIBLE_DEVICES {sw['cuda_visible_devices']})"],
             ["Packages", ", ".join(f"{k} {sw[k]}" for k in ("torch_geometric", "ogb", "rdkit", "numpy", "scipy", "scikit_learn", "pandas", "matplotlib", "tqdm"))],
         ], ["Item", "Value"]), "",
         "Full lists: `pip_freeze.txt`, `conda_list.txt`; GPU state: `nvidia_smi.txt` (serial numbers and UUIDs masked).", "",
         "## Environment recorded in the runs", "",
         *md_table([[R.SHORT[x["arm"]], x["seed"], x["env"]["gpu"], x["env"]["torch"], x["env"]["cuda_build"], x["env"]["pyg"], x["env"]["ogb"], x["env"]["python"],
                     x["env"]["platform"], x["env"]["num_workers"], x["notebook_version"], x["protocol"], x["config_hash"],
                     "; ".join(f"{r['time']} from epoch {r['from_epoch']} on {r['gpu']}" for r in x["resumes"]) or "none",
                     f"{x['gpu_hours']:.2f}", x["max_temp_c"]] for x in rec["runs"]],
                   ["Arm", "Seed", "GPU", "torch", "CUDA", "PyG", "OGB", "Python", "Platform", "Loader workers", "Notebook", "Protocol", "Config hash",
                    "Resumes", "GPU hours", "Max temp (C)"]), "",
         f"Execution settings (identical in all runs): {json.dumps(sorted({json.dumps(x['exec_settings'], sort_keys=True) for x in rec['runs']}))}. "
         f"EMA decay: {sorted({x['ema_decay'] for x in rec['runs']})}. Total GPU time of the 20 runs (sum of all epoch times, training and "
         f"validation; the final test passes, start-up and the debug runs are not included): **{rec['total_gpu_hours']:.1f} h**.", "",
         "## Frozen settings (prereg.json)", ""]
    base_cfg = rec["preregs"]["GPS_ema"]["frozen"]["config"]
    keys = sorted(set().union(*[set(p["frozen"]["config"]) for p in rec["preregs"].values()]))
    L += md_table([[k] + [rec["preregs"][arm]["frozen"]["config"].get(k, "") for arm in R.ARMS] for k in keys], ["Setting"] + [R.SHORT[a] for a in R.ARMS])
    L += ["", *md_table([[R.SHORT[a], p["config_hash"], p["frozen"]["notebook_version"], p["frozen"]["protocol"], p["frozen"]["epochs"], p["frozen"]["ema_decay"],
                          ", ".join(map(str, p["seeds"])), p["written"], len(p.get("amendments", []))] for a, p in rec["preregs"].items()],
                        ["Arm", "Config hash", "Notebook", "Protocol", "Epochs", "EMA decay", "Seeds", "Written", "Amendments"]), "",
          f"Checkpoint rule (all arms): {rec['preregs']['PairHGT']['frozen']['checkpoint_rule']}. The ablation margin (0.002) is defined in the "
          "notebook's settings cell (`ABLATION_RULE_MARGIN`), not in prereg.json.", "",
          f"Data split (scaffold, from the OGB split files): train {split['train']:,}, validation {split['valid']:,}, test {split['test']:,} molecules.", "",
          "## Operating conditions during the runs", "",
          "Not stored in the run files; reconstructed from the lab rotation's logs (rotation.log, gpu_cooler.log) and the GPU settings script. "
          "They can change the epoch times. They do not change what is computed (same code, settings and data); note that GPU results of these "
          "runs are not bitwise reproducible in any case, because scatter additions on the GPU are not deterministic.", "",
          *[f"* {n}" for n in notes], "",
          "## Privacy", "", env["privacy"] + ".", ""]
    txt = "\n".join(L)
    R.write_text(out / "environment.md", txt)
    boxed_setup_table(out / "setup_table.tex", hw, sw, sysi, rec, split)
    print("environment written to", out, "| runs made on this machine:", same, f"| GPU hours {rec['total_gpu_hours']:.1f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
