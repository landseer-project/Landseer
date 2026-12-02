#!/usr/bin/env python3
"""Deviation between replicate runs of the variance configs (stdlib only, read-only DB).

    python3 -I variance/analyze.py [--db PATH] [--orig RUN_ID ...] [--out DIR]

Finds the latest run of every var_* config listed in variance/manifest.csv, reads each
workflow's evaluation metrics and writes to DIR (default variance/out/):

  long.csv     one row per (dataset, combo, replicate, metric)
  summary.csv  per (dataset, combo, metric): n, mean, std, min, max, range, CV,
               the original paper-run value (--orig, replicate 0), the paper value
  reldiff.csv  Table 9's Rel Diff per replicate ((comb - alone) / alone, sign = better),
               its mean/std, the paper's value, and how many replicates agree in sign
               (|rel| <= 0.02 counts as no change, like the paper's 2% threshold)

--orig adds finished paper runs (e.g. the fin_cifar10_poisoned_trades run) as replicate
0. They are matched by base config and comb id, which the var_* configs keep unchanged.
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import math
import os
import sqlite3
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from combos import METRICS, SPEC, label  # noqa: E402

DEFAULT_DB = os.environ.get("LANDSEER_DB_PATH",
                            "/share/landseer/workspace-ayushi/Landseer/landseer.finrun.db")
# Technique (as in combo labels) -> paper metric alias used for its Rel Diff.
TECH_METRIC = {"AR_in": "m_AR", "OR_pre": "m_OR", "BK_post": "m_BK", "DP_in": "m_DP",
               "WM_pre": "m_WMtrig", "WM_in": "m_WMbit", "EX_dep": "m_EX", "GF_in": "m_GF"}
NOCHANGE = 0.02


def load_manifest():
    rows = list(csv.DictReader((HERE / "manifest.csv").open()))
    by_cfg = {(r["config"], r["comb_id"]): r for r in rows}
    by_base = {(r["base_config"], r["comb_id"]): r for r in rows if r["base_config"]}
    if any(not r["comb_id"] for r in rows):
        sys.exit("manifest.csv has no comb ids: regenerate it with combos.py write --check")
    return rows, by_cfg, by_base


def run_metrics(c, run_id):
    """{comb_id: {"evaluator.metric": value}} for one run (failed/skipped evals left out)."""
    out = collections.defaultdict(dict)
    q = ("select e.workflow_id, t.tool_id, e.metrics, e.success, e.skipped "
         "from evaluation_results e join tasks t on t.id = e.evaluation_task_id "
         "where t.experiment_run_id = ?")
    for wid, evaluator, metrics, ok, skipped in c.execute(q, (run_id,)):
        if not ok or skipped:
            continue
        comb = wid.split("-", 1)[1] if "-" in wid else wid
        for k, v in json.loads(metrics or "{}").items():
            if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v):
                out[comb][f"{evaluator}.{k}"] = float(v)
    return out


def stats(vals):
    n = len(vals)
    if not n:
        return dict(n=0)
    mean = statistics.fmean(vals)
    sd = statistics.stdev(vals) if n > 1 else 0.0
    return dict(n=n, mean=mean, std=sd, min=min(vals), max=max(vals), range=max(vals) - min(vals),
                cv=(sd / abs(mean)) if mean else "")


def sign(x):
    return 0 if abs(x) <= NOCHANGE else (1 if x > 0 else -1)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--db", default=DEFAULT_DB)
    p.add_argument("--orig", nargs="*", default=[], help="paper run ids (or short hashes) to add as replicate 0")
    p.add_argument("--out", default=str(HERE / "out"))
    a = p.parse_args()

    rows, by_cfg, by_base = load_manifest()
    c = sqlite3.connect(f"file:{a.db}?mode=ro", uri=True)
    configs = sorted({r["config"] for r in rows})
    long = []  # (dataset, combo, tables, replicate, run_id, metric, value)
    status = []
    for cfg in configs:
        run = c.execute("select id, status from experiment_runs where experiment_id = ? "
                        "order by created_at desc limit 1", (f"config_{cfg}",)).fetchone()
        if not run:
            status.append(f"  {cfg:34} no run")
            continue
        got = run_metrics(c, run[0])
        expected = [r for r in rows if r["config"] == cfg]
        missing = [r["combo"] for r in expected if not got.get(r["comb_id"])]
        status.append(f"  {cfg:34} {run[0]}  {run[1]:10} metrics for {len(expected) - len(missing)}/{len(expected)}")
        for r in expected:
            for k, v in got.get(r["comb_id"], {}).items():
                long.append((r["dataset"], r["combo"], r["tables"], int(r["replicate"]), run[0], k, v))
    for rid in a.orig:
        run = c.execute("select id, experiment_id from experiment_runs where id like ?", (f"%{rid}%",)).fetchone()
        if not run:
            sys.exit(f"--orig: no run matching {rid}")
        base = run[1].removeprefix("config_")
        got = run_metrics(c, run[0])
        seen = set()
        for (b, comb), r in by_base.items():
            if b == base and (r["dataset"], r["combo"]) not in seen:
                seen.add((r["dataset"], r["combo"]))
                for k, v in got.get(comb, {}).items():
                    long.append((r["dataset"], r["combo"], r["tables"], 0, run[0], k, v))
        status.append(f"  orig {base:29} {run[0]}  {len(seen)} combos")
    print("\n".join(status))

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "long.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "combo", "tables", "replicate", "run_id", "metric", "value"])
        w.writerows(sorted(long))

    # values[(ds, combo)][metric][replicate] = value
    values = collections.defaultdict(lambda: collections.defaultdict(dict))
    tables = {}
    for ds, combo, tb, rep, _, k, v in long:
        values[(ds, combo)][k][rep] = v
        tables[(ds, combo)] = tb
    paper = {}
    for combo, _, _, dss, pv in SPEC:
        for ds in dss:
            paper[(ds, label(combo))] = pv.get(ds, {})
    key_alias = {key: alias for alias, (key, _) in METRICS.items()}

    with (out / "summary.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "combo", "tables", "metric", "paper_metric", "n", "mean", "std", "min", "max",
                    "range", "cv", "replicates", "orig_run", "paper", "paper_minus_mean", "identical"])
        identical = 0
        for (ds, combo), metrics in sorted(values.items()):
            for k, reps in sorted(metrics.items()):
                vals = [v for r, v in sorted(reps.items()) if r >= 1]
                s = stats(vals)
                # Bit-identical across replicates: expected for deterministic evals of
                # deterministic tools, but if training metrics are identical too, the
                # replicates probably came from one cached run (backend without `replicate`).
                same = len(vals) > 1 and len(set(vals)) == 1
                identical += same
                alias = key_alias.get(k, "")
                pv = paper.get((ds, combo), {}).get(alias, "")
                w.writerow([ds, combo, tables[(ds, combo)], k, alias, s["n"], s.get("mean", ""), s.get("std", ""),
                            s.get("min", ""), s.get("max", ""), s.get("range", ""), s.get("cv", ""),
                            " ".join(f"{v:.4f}" for v in vals), reps.get(0, ""), pv,
                            (pv - s["mean"]) if pv != "" and s["n"] else "", int(same)])
        train = [k for (ds, combo), m in values.items() for k, reps in m.items()
                 if k == METRICS["acc"][0] and combo != "noop" and "_in" in combo
                 and len({v for r, v in reps.items() if r >= 1}) == 1 and sum(r >= 1 for r in reps) > 1]
        print(f"{identical} metric rows identical across all replicates")
        if train:
            print(f"WARNING: clean accuracy of {len(train)} trained combos is identical across replicates; "
                  "check the backend has the `replicate` change (else replicates replay one cached run)")

    with (out / "reldiff.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "combo", "tables", "technique", "paper_metric", "n", "mean", "std", "min", "max",
                    "replicates", "orig_run", "paper", "sign_agree"])
        for (ds, combo), metrics in sorted(values.items()):
            techs = [t.strip() for t in combo.replace("+", " / ").split(" / ")]
            if len(techs) < 2:
                continue
            for t in techs:
                alias = TECH_METRIC.get(t)
                if not alias:
                    continue
                key, direction = METRICS[alias]
                alone = values.get((ds, t), {}).get(key, {})
                comb = metrics.get(key, {})
                rel = {r: direction * (comb[r] - alone[r]) / alone[r]
                       for r in comb if r in alone and alone[r]}
                vals = [v for r, v in sorted(rel.items()) if r >= 1]
                s = stats(vals)
                pv = paper.get((ds, combo), {}).get(f"rel:{alias}", "")
                agree = (f"{sum(sign(v) == sign(pv) for v in vals)}/{len(vals)}" if pv != "" and vals else "")
                w.writerow([ds, combo, tables[(ds, combo)], t, alias, s["n"], s.get("mean", ""), s.get("std", ""),
                            s.get("min", ""), s.get("max", ""), " ".join(f"{v:+.4f}" for v in vals),
                            rel.get(0, ""), pv, agree])
    print(f"wrote {out}/long.csv, summary.csv, reldiff.csv")


if __name__ == "__main__":
    main()
