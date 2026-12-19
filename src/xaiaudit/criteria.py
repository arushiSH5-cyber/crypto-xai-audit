"""Explicit success / failure criteria for the audit, evaluated from results/cache/.

Each criterion turns one audit into a pass/fail question with a threshold that has a plain
meaning. The thresholds were written down AFTER the main results were known (during the paper
revision), so they summarise the results; they are not a pre-registered test. The raw value is
always reported next to the verdict.

    S1 skill         95% CI of accuracy lies above the "always up" accuracy
    S2 repeatable    the explainer's own top-1 feature changes in <= 5% of seed-only reruns
    S3 agreement     mean top-3 Jaccard between two explainers >= 0.5 (= 2 of 3 features shared)
    S4 retraining    mean top-3 Jaccard across refits >= 0.5 (seeds and bootstraps separately)
    S5 perturbation  at eps = 0.05 the top-1 feature changes no more often than the predicted class
    S6 informative   explanations are more stable than those of the no-skill control
                     (paired difference xgb - xgb_shuffled, 95% cluster-bootstrap CI above 0)
"""
from __future__ import annotations

import zlib
from pathlib import Path

import numpy as np
import pandas as pd

from .analysis import _cluster_codes, cluster_boot_mean, write_table

JACCARD_MIN = 0.5
RERUN_CHANGE_MAX = 0.05
EPS = 0.05
MODELS = ["xgb", "lgbm", "mlp"]
POINT = ["coin", "fold", "point"]


def _row(criterion, model, detail, value, lo, hi, threshold, passed) -> dict:
    return {"criterion": criterion, "model": model, "detail": detail, "value": value, "ci_lo": lo,
            "ci_hi": hi, "threshold": threshold, "verdict": "success" if passed else "failure"}


def control_comparison(cache: dict[str, pd.DataFrame], reps: int, seed: int) -> pd.DataFrame:
    """Paired (same point) difference between xgb and the same model trained on shuffled labels.

    Every metric is oriented so that a positive difference means the REAL model is more stable.
    """
    ag, rs, pt = cache["agreement_local"], cache["retrain_stability"], cache["perturbation"]
    parts = [("agreement, tree~kernel", ag[ag["pair"] == "tree~kernel"], "jaccard", 1),
             ("retraining, seeds", rs[rs["source"] == "seed"], "jaccard", 1),
             ("retraining, bootstraps", rs[rs["source"] == "bootstrap"], "jaccard", 1),
             ("perturbation, TreeSHAP eps=0.05",
              pt[(pt["method"] == "tree") & np.isclose(pt["eps"], EPS)], "top1_changed", -1)]
    rows = []
    for name, df, metric, sign in parts:
        real = df[df["model"] == "xgb"].set_index(POINT)[metric]
        ctrl = df[df["model"] == "xgb_shuffled"].set_index(POINT)[metric]
        assert real.index.is_unique and ctrl.index.is_unique and len(real) == len(ctrl)
        d = (sign * (real - ctrl.reindex(real.index))).rename("d").reset_index()
        rng = np.random.default_rng([seed, zlib.crc32(("control " + name).encode())])
        m, lo, hi = cluster_boot_mean(d["d"].to_numpy(), _cluster_codes(d), reps, rng)
        rows.append({"measure": name, "xgb": real.mean(), "xgb_shuffled": ctrl.mean(),
                     "advantage": m, "ci_lo": lo, "ci_hi": hi, "more_stable_than_control": lo > 0})
    return pd.DataFrame(rows)


def evaluate(tables: dict[str, pd.DataFrame], control: pd.DataFrame) -> pd.DataFrame:
    rows = []
    acc = tables["accuracy_by_regime"]
    for r in acc[acc["model"].isin(MODELS)].itertuples():
        rows.append(_row("S1 skill", r.model, r.regime, r.accuracy, r.acc_lo, r.acc_hi,
                         r.always_up_acc, r.acc_lo > r.always_up_acc))
    nf = tables["noise_floor_summary"]
    for r in nf[(nf["regime"] == "all") & nf["model"].isin(MODELS)].itertuples():
        rows.append(_row("S2 repeatable", r.model, r.method, r.ref_top1_changed, np.nan, np.nan,
                         RERUN_CHANGE_MAX, r.ref_top1_changed <= RERUN_CHANGE_MAX))
    ag = tables["agreement_local_summary"]
    for r in ag[(ag["regime"] == "all") & ag["model"].isin(MODELS)].itertuples():
        rows.append(_row("S3 agreement", r.model, r.pair, r.jaccard, r.jaccard_lo, r.jaccard_hi,
                         JACCARD_MIN, r.jaccard >= JACCARD_MIN))
    rs = tables["retrain_summary"]
    for r in rs[(rs["regime"] == "all") & rs["model"].isin(MODELS)].itertuples():
        rows.append(_row("S4 retraining", r.model, r.source, r.jaccard, r.jaccard_lo, r.jaccard_hi,
                         JACCARD_MIN, r.jaccard >= JACCARD_MIN))
    ps = tables["perturbation_summary"]
    ps = ps[(ps["regime"] == "all") & ps["model"].isin(MODELS) & np.isclose(ps["eps"], EPS)]
    for r in ps.itertuples():
        rows.append(_row("S5 perturbation", r.model, r.method, r.top1_changed, r.top1_changed_lo,
                         r.top1_changed_hi, r.flip_rate, r.top1_changed <= r.flip_rate))
    for r in control.itertuples():
        rows.append(_row("S6 informative", "xgb", r.measure, r.advantage, r.ci_lo, r.ci_hi, 0.0,
                         r.more_stable_than_control))
    return pd.DataFrame(rows)


def run_criteria(cfg: dict) -> pd.DataFrame:
    res = Path(cfg["results_dir"])
    names = ["accuracy_by_regime", "noise_floor_summary", "agreement_local_summary",
             "retrain_summary", "perturbation_summary"]
    tables = {n: pd.read_csv(res / "tables" / f"{n}.csv") for n in names}
    cache = {n: pd.read_csv(res / "cache" / f"{n}.csv")
             for n in ["agreement_local", "retrain_stability", "perturbation"]}
    control = control_comparison(cache, cfg["ci_boot_reps"], cfg["base_seed"])
    write_table(control, "control_comparison", res / "tables")
    out = evaluate(tables, control)
    write_table(out, "success_criteria", res / "tables")
    return out
