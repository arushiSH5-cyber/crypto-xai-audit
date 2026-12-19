import numpy as np
import pandas as pd

from xaiaudit.config import get_config
from xaiaudit.criteria import control_comparison, run_criteria


def _cache(shift):
    rng = np.random.default_rng(0)
    base = pd.DataFrame([(c, f, p) for c in "ab" for f in range(10) for p in range(10)],
                        columns=["coin", "fold", "point"])
    noise = rng.normal(0, 0.05, len(base))
    real, ctrl = base.assign(model="xgb", v=0.5 + shift + noise), base.assign(model="xgb_shuffled", v=0.5)
    df = pd.concat([real, ctrl])
    return {"agreement_local": df.assign(pair="tree~kernel", jaccard=df["v"]),
            "retrain_stability": pd.concat([df.assign(source=s, jaccard=df["v"]) for s in ("seed", "bootstrap")]),
            "perturbation": df.assign(method="tree", eps=0.05, top1_changed=1 - df["v"])}


def test_control_comparison_detects_planted_advantage_and_null():
    won = control_comparison(_cache(0.1), 500, 0)
    assert won["more_stable_than_control"].all()
    assert np.allclose(won["advantage"], 0.1, atol=0.02)       # sign is right for every metric
    assert not control_comparison(_cache(-0.1), 500, 0)["more_stable_than_control"].any()


def test_committed_verdicts_follow_from_values(tmp_path):
    import shutil
    from pathlib import Path
    root = Path(__file__).resolve().parents[1] / "results"
    for d in ("cache", "tables"):
        shutil.copytree(root / d, tmp_path / d)
    out = run_criteria(get_config(overrides={"results_dir": str(tmp_path)}))
    committed = pd.read_csv(root / "tables" / "success_criteria.csv")
    pd.testing.assert_frame_equal(pd.read_csv(tmp_path / "tables" / "success_criteria.csv"), committed)
    low_is_good = out["criterion"].isin(["S2 repeatable", "S5 perturbation"])
    ci_based = out["criterion"].isin(["S1 skill", "S6 informative"])
    x = np.where(ci_based, out["ci_lo"], out["value"])
    ok = np.where(low_is_good, x <= out["threshold"], np.where(ci_based, x > out["threshold"], x >= out["threshold"]))
    assert ((out["verdict"] == "success") == ok).all()
