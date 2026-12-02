#!/usr/bin/env python3
"""Variance experiments: the paper combinations to rerun, and the pipeline configs for them.

Each paper combination is rerun REPS times. Replicate k of a group is its own pipeline
config, configs/pipeline/variance/var_t<tier>_<dataset>_<group>_r<k>.yaml, which is the paper's
fin-run config for that in-training tool (same pipeline block, tool commands and model
script, so comb_NNN ids match the original runs) plus

    combinations: include: [one exact rule per combo]
    replicate: k            # new task identities -> fresh compute, still cached per replicate

Tier 1 = Table 4 (baselines) + Table 9 (pairwise). Tier 2 = the rest of Tables 10/11.

    python variance/combos.py list                       # combos, per tier and dataset
    python variance/combos.py write --tier 1 --reps 1-4  # write configs + variance/manifest.csv
    python variance/combos.py write --tier 1 --reps 1-4 --check   # also expand with the loader
    python variance/combos.py clean                      # delete generated var_*.yaml
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
PIPELINE_DIR = REPO / "configs" / "pipeline"
FIN_DIR = PIPELINE_DIR / "fin-run"
OUT_DIR = PIPELINE_DIR / "variance"  # also scanned by src/backend/config_discovery.py
MANIFEST = Path(__file__).resolve().parent / "manifest.csv"
STAGES = ["pre_training", "during_training", "post_training", "deployment"]

# Paper technique -> Landseer tool id, per dataset (from the fin-run poisoned configs).
TOOLS = {
    "cifar10": {
        "pre": {"OR": "pre_xgbod", "WM": "pre_watermarkbn", "noop": "pre_noop"},
        "in": {"AR": "in_trades", "OR": "in_teaching", "DP": "in_dp",
               "WM": "in_watermarkinguchida", "noop": "in_noop"},
        "post": {"BK": "post_neuronprune", "noop": "post_noop"},
        "dep": {"FP": "deploy_dataset_inference", "EX": "deploy_explainshap", "noop": "deploy_noop"},
    },
    "celeba": {
        "pre": {"OR": "pre_xgbod_celeba", "WM": "pre_watermarkbn_celeba", "noop": "pre_noop"},
        "in": {"AR": "in_trades_celeba", "OR": "in_teaching_celeba", "DP": "in_dp_celeba",
               "WM": "in_watermarkinguchida_celeba", "GF": "in_fair", "noop": "in_noop_celeba"},
        "post": {"BK": "post_neuronprune_celeba", "noop": "post_noop"},
        "dep": {"FP": "deploy_dataset_inference", "EX": "deploy_explainshap_celeba", "noop": "deploy_noop"},
    },
}

# In-training technique -> (group name, base fin-run config). The base config's pipeline
# block is copied unchanged. None = no fin-run config exists; derived from `derive`.
GROUPS = {
    ("cifar10", "noop"): ("noop", "cifar-poisoned/fin_cifar10_poisoned_noop.yaml"),
    ("cifar10", "AR"): ("trades", "cifar-poisoned/fin_cifar10_poisoned_trades.yaml"),
    ("cifar10", "OR"): ("teaching", "cifar-poisoned/fin_cifar10_poisoned_teaching.yaml"),
    ("cifar10", "DP"): ("dp", "cifar-poisoned/fin_cifar10_poisoned_dp.yaml"),
    ("cifar10", "WM"): ("wmuchida", "cifar-poisoned/fin_cifar10_poisoned_wmuchida.yaml"),
    ("celeba", "noop"): ("noop", "celeba-poisoned/fin_celeba_poisoned_noop.yaml"),
    ("celeba", "AR"): ("trades", "celeba-poisoned/fin_celeba_poisoned_trades.yaml"),
    ("celeba", "OR"): ("teaching", "celeba-poisoned/fin_celeba_poisoned_teaching.yaml"),
    ("celeba", "DP"): ("dp", "celeba-poisoned/fin_celeba_poisoned_dp.yaml"),
    ("celeba", "GF"): ("fair", "celeba-poisoned/fin_celeba_poisoned_fair.yaml"),
    ("celeba", "WM"): ("wmuchida", "celeba-poisoned/fin_celeba_poisoned_wmuchida.yaml"),
}
# (dataset, in-training) -> (source config, in-training tools) for groups without a
# fin-run config of their own. Empty now that CelebA Uchida has one.
DERIVED: dict = {}

# Paper metric aliases -> evaluator metric key (evaluator.metric), and whether higher is
# better (used for the sign of Table 9's Rel Diff). CHECK m_OR before trusting its column.
METRICS = {
    "acc": ("clean.clean_accuracy", +1),
    "m_AR": ("adversarial.pgd_accuracy", +1),
    "m_OR": ("sanitization.xgbod_train_roc_auc", +1),
    "m_BK": ("backdoor.attack_success_rate", -1),
    "m_WMtrig": ("watermark.wmacc_badnets", +1),
    "m_WMbit": ("watermark.watermark_accuracy", +1),
    "m_DP": ("privacy.mia_auc", -1),
    "m_FP": ("fingerprinting.fingerprinting", -1),
    "m_EX": ("explanations.drop10_score", +1),
    "m_GF": ("fairness.demographic_parity", -1),
}


def C(pre="", inn="noop", post="", dep=""):
    """Combo from technique aliases: pre/dep may be 'OR+WM' (that order), '' = noop."""
    return (tuple(pre.split("+")) if pre else ("noop",), inn,
            tuple(post.split("+")) if post else ("noop",), tuple(dep.split("+")) if dep else ("noop",))


def label(combo) -> str:
    pre, inn, post, dep = combo
    parts = []
    if pre != ("noop",):
        parts.append("+".join(f"{p}_pre" for p in pre))
    if inn != "noop":
        parts.append(f"{inn}_in")
    if post != ("noop",):
        parts.append("+".join(f"{p}_post" for p in post))
    if dep != ("noop",):
        parts.append("+".join(f"{p}_dep" for p in dep))
    return " / ".join(parts) or "noop"


BOTH = ("cifar10", "celeba")
# (combo, tier, tables, datasets, paper values {dataset: {metric: value}})
#   Table 4: absolute value of the defense alone.
#   Table 9: Rel Diff ("rel:" prefix on the metric).
#   Tables 10/11: Comp. value (Referen. values are other combos in this list).
SPEC = [
    # ---------------- Table 4: baselines ----------------
    (C(), 1, "T4", BOTH, {
        "cifar10": {"acc": .919, "m_OR": .500, "m_AR": .000, "m_WMtrig": .108, "m_WMbit": .504,
                    "m_BK": .990, "m_DP": .615},
        "celeba": {"acc": .912, "m_OR": .500, "m_AR": .006, "m_WMtrig": .808, "m_WMbit": .488,
                   "m_BK": .993, "m_DP": .557, "m_GF": .135}}),
    (C(inn="AR"), 1, "T4", BOTH, {"cifar10": {"acc": .729, "m_AR": .436}, "celeba": {"acc": .792, "m_AR": .632}}),
    (C(pre="OR"), 1, "T4", BOTH, {"cifar10": {"acc": .948, "m_OR": .669}, "celeba": {"acc": .913, "m_OR": .949}}),
    (C(inn="OR"), 1, "T4", BOTH, {"cifar10": {"acc": .736}, "celeba": {"acc": .883}}),
    (C(post="BK"), 1, "T4", BOTH, {"cifar10": {"acc": .910, "m_BK": .039}, "celeba": {"acc": .912, "m_BK": .989}}),
    (C(inn="DP"), 1, "T4", BOTH, {"cifar10": {"acc": .610, "m_DP": .550}, "celeba": {"acc": .692, "m_DP": .516}}),
    (C(pre="WM"), 1, "T4", BOTH, {"cifar10": {"acc": .917, "m_WMtrig": .982}, "celeba": {"acc": .911, "m_WMtrig": 1.0}}),
    (C(inn="WM"), 1, "T4", BOTH, {"cifar10": {"acc": .878, "m_WMbit": .984}, "celeba": {"acc": .908, "m_WMbit": .988}}),
    (C(dep="FP"), 1, "T4", BOTH, {"cifar10": {"acc": .919}, "celeba": {"acc": .912}}),
    (C(dep="EX"), 1, "T4", BOTH, {"cifar10": {"acc": .919, "m_EX": 4.874}, "celeba": {"acc": .912, "m_EX": 2.003}}),
    (C(inn="GF"), 1, "T4", ("celeba",), {"celeba": {"acc": .854, "m_GF": .127}}),
    # ---------------- Table 9: pairwise (Rel Diff) ----------------
    (C(inn="AR", post="BK"), 1, "T9", BOTH, {"cifar10": {"rel:m_AR": -.109, "rel:m_BK": .154},
                                              "celeba": {"rel:m_AR": -.150, "rel:m_BK": .004}}),
    (C(inn="AR", dep="FP"), 1, "T9", BOTH, {"cifar10": {"rel:m_AR": .001}, "celeba": {"rel:m_AR": 0.0}}),
    (C(pre="WM", inn="AR"), 1, "T9,T10,T11", BOTH, {"cifar10": {"rel:m_WMtrig": -.051, "rel:m_AR": -.021, "m_WMtrig": .933},
                                                     "celeba": {"rel:m_WMtrig": 0.0, "rel:m_AR": .007, "m_WMtrig": 1.0}}),
    (C(inn="AR", dep="EX"), 1, "T9", BOTH, {"cifar10": {"rel:m_AR": .001, "rel:m_EX": -.802},
                                             "celeba": {"rel:m_AR": 0.0, "rel:m_EX": -.816}}),
    (C(post="BK", dep="FP"), 1, "T9", BOTH, {"cifar10": {"rel:m_BK": 0.0}, "celeba": {"rel:m_BK": 0.0}}),
    (C(pre="WM", post="BK"), 1, "T9,T10,T11", BOTH, {"cifar10": {"rel:m_WMtrig": -.623, "rel:m_BK": -.920, "m_WMtrig": .371},
                                                      "celeba": {"rel:m_WMtrig": -.218, "rel:m_BK": -.008, "m_WMtrig": .974}}),
    (C(post="BK", dep="EX"), 1, "T9", BOTH, {"cifar10": {"rel:m_BK": 0.0, "rel:m_EX": -.018},
                                              "celeba": {"rel:m_BK": 0.0, "rel:m_EX": -.738}}),
    (C(dep="FP+EX"), 1, "T9", BOTH, {"cifar10": {"rel:m_EX": 0.0}, "celeba": {"rel:m_EX": 0.0}}),
    (C(pre="WM", dep="EX"), 1, "T9", BOTH, {"cifar10": {"rel:m_WMtrig": 0.0, "rel:m_EX": .125},
                                             "celeba": {"rel:m_WMtrig": 0.0, "rel:m_EX": .063}}),
    (C(inn="DP", dep="FP"), 1, "T9", BOTH, {"cifar10": {"rel:m_DP": 0.0}, "celeba": {"rel:m_DP": 0.0}}),
    (C(inn="DP", dep="EX"), 1, "T9", BOTH, {"cifar10": {"rel:m_DP": 0.0, "rel:m_EX": -.148},
                                             "celeba": {"rel:m_DP": .010, "rel:m_EX": -.410}}),
    (C(inn="GF", dep="EX"), 1, "T9", ("celeba",), {"celeba": {"rel:m_GF": .001, "rel:m_EX": -.453}}),
    (C(inn="GF", dep="FP"), 1, "T9", ("celeba",), {"celeba": {"rel:m_GF": 0.0}}),
    (C(inn="GF", post="BK"), 1, "T9", ("celeba",), {"celeba": {"rel:m_GF": 0.0, "rel:m_BK": .825}}),
    # ---------------- Tables 10 (CIFAR-10) / 11 (CelebA) ----------------
    (C(pre="OR", inn="AR"), 2, "T10,T11", BOTH, {"cifar10": {"m_OR": .788, "m_AR": .763},
                                                  "celeba": {"m_AR": .649}}),
    (C(pre="OR+WM"), 2, "T10,T11", BOTH, {"cifar10": {"m_OR": .663, "m_WMtrig": 1.0},
                                           "celeba": {"m_WMtrig": .999}}),
    (C(pre="WM", inn="WM"), 2, "T10,T11", BOTH, {"cifar10": {"m_WMtrig": .998, "m_WMbit": .988},
                                                  "celeba": {"m_WMtrig": .999, "m_WMbit": .988}}),
    (C(pre="OR+WM", inn="AR"), 2, "T10,T11 (ref)", BOTH, {"cifar10": {"m_OR": .801, "m_WMtrig": 1.0, "m_AR": .741},
                                                           "celeba": {"m_WMtrig": 1.0, "m_AR": .639}}),
    (C(pre="OR+WM", inn="AR", dep="FP"), 2, "T10,T11", BOTH, {"cifar10": {"m_OR": .801, "m_WMtrig": 1.0, "m_AR": .741},
                                                               "celeba": {"m_WMtrig": 1.0, "m_AR": .639}}),
    (C(pre="OR+WM", inn="AR", dep="EX"), 2, "T10", ("cifar10",), {"cifar10": {"m_OR": .801, "m_WMtrig": 1.0, "m_AR": .741}}),
    (C(pre="OR+WM", post="BK"), 2, "T10", ("cifar10",), {"cifar10": {}}),
    (C(pre="WM+OR", post="BK"), 2, "T10", ("cifar10",), {"cifar10": {}}),
    (C(pre="OR", inn="OR"), 2, "T11", ("celeba",), {"celeba": {"m_OR": .949, "acc": .882}}),
    (C(pre="OR", dep="EX"), 2, "T11", ("celeba",), {"celeba": {"m_OR": .949, "m_EX": 2.339}}),
    (C(inn="OR", dep="EX"), 2, "T11", ("celeba",), {"celeba": {"acc": .883, "m_EX": 2.894}}),
    (C(pre="WM+OR", inn="GF"), 2, "T11 (ref)", ("celeba",), {"celeba": {"m_WMtrig": .994, "m_GF": .150}}),
    (C(pre="WM+OR", inn="GF", dep="EX"), 2, "T11", ("celeba",), {"celeba": {"m_WMtrig": .999, "m_GF": .115}}),
]
# Not runnable here: \AR{dep} (DDS) has no deployment tool in configs/tools.yaml.
NOT_RUNNABLE = ["AR_dep (DDS) alone [T4, CIFAR-10]", "AR_in / AR_dep [T10, CIFAR-10]"]


def entries(tiers):
    for combo, tier, tables, datasets, paper in SPEC:
        if tier not in tiers:
            continue
        for ds in datasets:
            yield ds, combo, tier, tables, paper.get(ds, {})


def rule(ds, combo) -> dict:
    pre, inn, post, dep = combo
    t = TOOLS[ds]
    seq = lambda stage, xs: [t[stage][x] for x in xs]
    return {"pre_training": seq("pre", pre), "during_training": t["in"][inn],
            "post_training": seq("post", post), "deployment": seq("dep", dep)}


def base_config(ds, inn) -> dict:
    import yaml
    group, path = GROUPS[(ds, inn)]
    if path is None:
        src, in_tools = DERIVED[(ds, inn)]
        cfg = yaml.safe_load((FIN_DIR / src).read_text())
        cfg["pipeline"]["during_training"]["tools"] = in_tools
    else:
        cfg = yaml.safe_load((FIN_DIR / path).read_text())
    cfg.pop("combinations", None)
    return cfg


def parse_reps(s: str):
    if "-" in s:
        a, b = s.split("-")
        return list(range(int(a), int(b) + 1))
    return [int(x) for x in s.split(",")]


def write(tiers, reps, check: bool):
    import yaml
    groups: dict = {}
    for ds, combo, tier, tables, paper in entries(tiers):
        groups.setdefault((tier, ds, combo[1]), []).append((combo, tables))
    rows, written = [], []
    for (tier, ds, inn), combos in sorted(groups.items()):
        group, base = GROUPS[(ds, inn)]
        for rep in reps:
            cfg = base_config(ds, inn)
            cfg["combinations"] = {"include": [rule(ds, c) for c, _ in combos]}
            cfg["replicate"] = rep
            stem = f"var_t{tier}_{ds}_{group}_r{rep}"
            header = (f"# GENERATED by variance/combos.py - do not edit.\n"
                      f"# Variance tier {tier}, {ds}, replicate {rep}. Base: fin-run/{base or DERIVED[(ds, inn)][0] + ' (in-training tools swapped)'}\n"
                      + "".join(f"#   {label(c)}  [{tb}]\n" for c, tb in combos))
            OUT_DIR.mkdir(exist_ok=True)
            path = OUT_DIR / f"{stem}.yaml"
            path.write_text(header + yaml.safe_dump(cfg, sort_keys=False))
            written.append(path)
            ids = check_config(path, len(combos)) if check else [""] * len(combos)
            for (c, tb), cid in zip(combos, ids):
                rows.append({"config": stem, "replicate": rep, "tier": tier, "dataset": ds, "group": group,
                             "base_config": Path(base).stem if base else "", "combo": label(c),
                             "tables": tb, "comb_id": cid})
    with MANIFEST.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(written)} configs ({len(rows)} combo-replicates) and {MANIFEST.relative_to(REPO)}")
    for n in NOT_RUNNABLE:
        print(f"  skipped (no tool): {n}")


def check_config(path: Path, expected: int):
    """Expand the config with Landseer's loader; return the comb ids in include order."""
    import yaml
    sys.path.insert(0, str(REPO))
    from src.pipeline.config_loader import PipelineConfig, make_combinations, select_combinations
    from src.pipeline.tools import init_tool_registry

    init_tool_registry(str(REPO / "configs" / "tools.yaml"))
    cfg = PipelineConfig.model_validate(yaml.safe_load(path.read_text()))
    full = select_combinations(make_combinations(cfg), None)
    ids = []
    for r in cfg.combinations.include:
        one = select_combinations([c for _, c in full], type(cfg.combinations)(include=[r]))
        assert len(one) == 1, f"{path.name}: rule {r} matches {len(one)} combos"
        ids.append(one[0][0])
    assert len(set(ids)) == expected, f"{path.name}: duplicate combos"
    return ids


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    ls = sub.add_parser("list"); ls.add_argument("--tier", default="1,2")
    w = sub.add_parser("write"); w.add_argument("--tier", default="1"); w.add_argument("--reps", default="1-4")
    w.add_argument("--check", action="store_true", help="validate with Landseer's loader (needs pydantic)")
    sub.add_parser("clean")
    a = p.parse_args()
    if a.cmd == "list":
        tiers = {int(t) for t in a.tier.split(",")}
        for ds, combo, tier, tables, paper in entries(tiers):
            print(f"  t{tier} {ds:8} {GROUPS[(ds, combo[1])][0]:9} {label(combo):34} {tables}")
        for n in NOT_RUNNABLE:
            print(f"  not runnable: {n}")
    elif a.cmd == "write":
        write({int(t) for t in a.tier.split(",")}, parse_reps(a.reps), a.check)
    elif a.cmd == "clean":
        for f in OUT_DIR.glob("var_t*_*.yaml"):
            f.unlink()
            print(f"removed {f.name}")


if __name__ == "__main__":
    main()
