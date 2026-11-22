"""Rebuild tests/output/<dataset>_verification.{md,json} from the run log, for a run whose report writer failed after all checks had run
(peptides_struct, 2026-11-22: a JSON serialisation error in the final debug-report dump, fixed afterwards). Every line used here is
the run's own PASS / FAIL output; nothing is re-run. Also copies the run folders' prereg.json files to prereg/<dataset>/<arm>/.

    python tests/report_from_log.py --dataset peptides_struct --log tests/output/logs/peptides_struct_final.log
"""
import argparse, json, re, shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "tests" / "output"
TAGS = {"peptides_struct": "ep200_peptides_struct", "peptides_func": "ep200_peptides_func", "molhiv": "ep100_molhiv"}

ap = argparse.ArgumentParser(); ap.add_argument("--dataset", required=True); ap.add_argument("--log", required=True); a = ap.parse_args()
LOG = Path(a.log).resolve()
text = LOG.read_text(errors="replace").replace("\r", "\n")
rows, exc = [], {}
pat = re.compile(r"^\[(PASS|FAIL)\] check (\S+): (.*?) \(([\d.]+) s(?:, (\w+))?\)(?: \| (.*))?$")
for line in text.splitlines():
    m = pat.match(line.strip())
    if m:
        rows.append(dict(id=m.group(2), name=m.group(3), passed=m.group(1) == "PASS", seconds=float(m.group(4)), device=m.group(5) or "cuda", summary=m.group(6) or ""))
    m2 = re.match(r"^\[FAIL, accepted exception\] check (\S+): (.*)$", line.strip())
    if m2:
        exc[m2.group(1)] = m2.group(2)
code = re.search(r"notebook code-cell hash (\w+)", text).group(1)
pre = {arm: json.loads((Path.home() / "thesis/outputs/pairhgt/outputs" / f"gps_conf_{arm}_{TAGS[a.dataset]}" / "prereg.json").read_text()) for arm in ("GPS_ema", "PairHGT")}
ver = pre["PairHGT"].get("verification", {})
evidence = {e["check"]: e for e in ver.get("accepted_exceptions", [])}
order = ["A1", "1", "2", "3", "4", "5", "6", "7", "8", "A2", "9", "10", "11", "12", "13", "13b", "A3"]
rows.sort(key=lambda r: order.index(r["id"]) if r["id"] in order else 99)
L = [f"# Verification: {a.dataset}", "", f"Code-cell hash {code}. Report rebuilt from the run log `{LOG.relative_to(ROOT)}` (the report writer failed after "
     "all checks had run, because of a JSON serialisation error in the final debug-report dump; fixed). Every row below is the run's own output.", "",
     "| Check | Device | Result | Time (s) | Summary |", "|---|---|---|---|---|"]
for r in rows:
    res = "PASS" if r["passed"] else ("FAIL, accepted exception (below)" if r["id"] in exc else "FAIL")
    L.append(f"| {r['id']}: {r['name']} | {r['device']} | {res} | {r['seconds']:.1f} | {r['summary'].replace('|', '/')} |")
if exc:
    L += ["", "## Accepted exceptions", ""]
    for cid, dec in exc.items():
        e = evidence.get(cid, {})
        L += [f"* Check {cid}: FAIL. Decision: {e.get('decision', dec)}.", f"  Evidence: {e.get('evidence', 'see prereg.json')}",
              "  The decision and the evidence are also recorded in prereg.json of both arms (key 'verification')."]
L += ["", "prereg.json of both arms: " + ", ".join(f"{arm} config hash {p['config_hash']}, exec settings {p['exec_settings']}" for arm, p in pre.items()) + "."]
(OUT / f"{a.dataset}_verification.md").write_text("\n".join(L) + "\n")
(OUT / f"{a.dataset}_verification.json").write_text(json.dumps(dict(dataset=a.dataset, code_cells_sha256_16=code, source_log=str(LOG.relative_to(ROOT)),
                                                                  checks=rows, accepted_exceptions=exc, prereg={k: v["config_hash"] for k, v in pre.items()}), indent=1))
for arm in pre:
    dst = ROOT / "prereg" / a.dataset / arm / "prereg.json"; dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(Path.home() / "thesis/outputs/pairhgt/outputs" / f"gps_conf_{arm}_{TAGS[a.dataset]}" / "prereg.json", dst)
n_ok = sum(r["passed"] for r in rows)
print(f"{a.dataset}: {n_ok}/{len(rows)} passed, {len(exc)} accepted exception(s) -> {OUT / (a.dataset + '_verification.md')}; prereg copied")
