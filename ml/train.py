"""Train and honestly evaluate the forecast-correction models.

Usage:  uv run --group ml python ml/train.py

Evaluation = unseen stations AND unseen year:
  stations are split into 5 groups; for each group, models train on the OTHER stations' data
  from before the test year, then predict this group's stations during the test year.
Every test prediction is therefore for a place and a period the model never saw.

Compared: raw forecast, a linear correction on the same features (classic MOS-style baseline),
and LightGBM. The deployed model is retrained on all stations' pre-test data.
"""

from __future__ import annotations

import datetime as dt
import json
import sys

import joblib
import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.linear_model import Ridge  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from common import DATASET, MODEL_DIR, REPORT_DIR, TEST_START  # noqa: E402

from hikesafe.engine.correction.features import FEATURE_NAMES  # noqa: E402

TARGETS = {"wg": "fc_wg", "ws": "fc_ws", "t": "fc_t"}
LABELS = {"wg": "Wind gusts (m/s)", "ws": "Mean wind (m/s)", "t": "Temperature (C)"}
GUST_DANGER = 15.0  # m/s, threshold for the detection scores (matches the exposed caution level)
LGB_PARAMS = dict(
    n_estimators=400,
    learning_rate=0.05,
    num_leaves=63,
    min_child_samples=200,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    verbose=-1,
)


def lgbm(alpha: float) -> lgb.LGBMRegressor:
    return lgb.LGBMRegressor(objective="quantile", alpha=alpha, **LGB_PARAMS)


def linear():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=1.0))


def detection(obs: np.ndarray, fc: np.ndarray, thr: float) -> dict:
    hit = np.sum((obs >= thr) & (fc >= thr))
    miss = np.sum((obs >= thr) & (fc < thr))
    false = np.sum((obs < thr) & (fc >= thr))
    pod = hit / (hit + miss) if hit + miss else float("nan")
    far = false / (hit + false) if hit + false else float("nan")
    csi = hit / (hit + miss + false) if hit + miss + false else float("nan")
    return {
        "events": int(hit + miss),
        "pod": round(float(pod), 3),
        "far": round(float(far), 3),
        "csi": round(float(csi), 3),
    }


def main() -> None:
    data = pd.read_parquet(DATASET)
    test_ts = dt.datetime.combine(TEST_START, dt.time(0), dt.UTC).timestamp()
    data["is_test"] = data["time"] >= test_ts
    data["fell"] = (data["above_treeline"] > 0) | (data["rel_1km"] > 100)
    stations = data["fmisid"].unique()
    folds = list(GroupKFold(n_splits=5).split(stations, groups=stations))

    results = []
    preds = {}
    for key, fc_col in TARGETS.items():
        res_col, obs_col = f"res_{key}", f"{key}_obs"
        d = data[data[res_col].notna()]
        pred_ml = pd.Series(np.nan, index=d.index)
        pred_lin = pd.Series(np.nan, index=d.index)
        for k, (_, test_idx) in enumerate(folds):
            held = set(stations[test_idx])
            tr = d[~d["fmisid"].isin(held) & ~d["is_test"]]
            te = d[d["fmisid"].isin(held) & d["is_test"]]
            if te.empty:
                continue
            m = lgbm(0.5).fit(tr[FEATURE_NAMES].to_numpy(), tr[res_col])
            pred_ml.loc[te.index] = m.predict(te[FEATURE_NAMES].to_numpy())
            lin = linear().fit(tr[FEATURE_NAMES].to_numpy(), tr[res_col])
            pred_lin.loc[te.index] = lin.predict(te[FEATURE_NAMES].to_numpy())
            print(f"{key} fold {k + 1}/5: train {len(tr):,} rows, test {len(te):,}", flush=True)
        te = d[d["is_test"] & pred_ml.notna()]
        obs = te[obs_col].to_numpy()
        variants = {
            "raw forecast": te[fc_col].to_numpy(),
            "linear correction": (te[fc_col] + pred_lin.loc[te.index]).to_numpy(),
            "ML correction": (te[fc_col] + pred_ml.loc[te.index]).to_numpy(),
        }
        if key in ("ws", "wg"):
            variants = {k: np.maximum(v, 0) for k, v in variants.items()}
        preds[key] = (te, variants)
        for group, mask in (
            ("all stations", np.ones(len(te), bool)),
            ("fell stations", te["fell"].to_numpy()),
        ):
            if mask.sum() == 0:
                continue
            for name, v in variants.items():
                err = v[mask] - obs[mask]
                row = {
                    "target": key,
                    "group": group,
                    "variant": name,
                    "n": int(mask.sum()),
                    "mae": round(float(np.mean(np.abs(err))), 3),
                    "bias": round(float(np.mean(err)), 3),
                    "rmse": round(float(np.sqrt(np.mean(err**2))), 3),
                }
                if key == "wg":
                    row |= {
                        f"danger_{k}": val
                        for k, val in detection(obs[mask], v[mask], GUST_DANGER).items()
                    }
                results.append(row)

    table = pd.DataFrame(results)
    print(table.to_string(index=False))

    # --- deployable model: all stations, all pre-test data ---------------------------------------
    models = {}
    for key in TARGETS:
        d = data[data[f"res_{key}"].notna() & ~data["is_test"]]
        alphas = (0.1, 0.5, 0.9) if key == "wg" else (0.5,)
        models[key] = {a: lgbm(a).fit(d[FEATURE_NAMES].to_numpy(), d[f"res_{key}"]) for a in alphas}
        print(f"final {key}: trained on {len(d):,} rows", flush=True)

    # Interval coverage of the gust 10-90% band, from fold models is costly; use the final model
    # on the test year (stations seen, year unseen) as an indication, clearly labelled.
    te = data[data["is_test"] & data["res_wg"].notna()]
    lo = te["fc_wg"] + models["wg"][0.1].predict(te[FEATURE_NAMES].to_numpy())
    hi = te["fc_wg"] + models["wg"][0.9].predict(te[FEATURE_NAMES].to_numpy())
    coverage = float(((te["wg_obs"] >= lo) & (te["wg_obs"] <= hi)).mean())

    train_rows = data[~data["is_test"]]
    version = dt.date.today().isoformat()
    bundle = {
        "version": version,
        "features": FEATURE_NAMES,
        "models": models,
        "terrain_range": {
            k: [float(train_rows[k].min()), float(train_rows[k].max())]
            for k in ("ele", "rel_1km", "rel_3km", "rugged_3km", "lat")
        },
        "stations": int(data["fmisid"].nunique()),
        "test_start": TEST_START.isoformat(),
        "metrics": results,
        "gust_band_coverage_test_year": round(coverage, 3),
    }
    joblib.dump(bundle, MODEL_DIR / "model.joblib", compress=3)
    (REPORT_DIR / "evaluation.json").write_text(
        json.dumps({k: v for k, v in bundle.items() if k != "models"}, indent=2), encoding="utf-8"
    )
    report(table, preds, bundle, data)
    print(f"saved model {version}; gust 10-90% band coverage on test year: {coverage:.1%}")


def report(table: pd.DataFrame, preds: dict, bundle: dict, data: pd.DataFrame) -> None:
    order = ["raw forecast", "linear correction", "ML correction"]
    colors = ["#9b968c", "#5b7fa6", "#1f3a5f"]

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    for ax, key in zip(axes, TARGETS, strict=True):
        t = table[table["target"] == key]
        groups = ["all stations", "fell stations"]
        x = np.arange(len(groups))
        for i, v in enumerate(order):
            vals = [t[(t["group"] == g) & (t["variant"] == v)]["mae"].squeeze() for g in groups]
            ax.bar(x + (i - 1) * 0.26, vals, 0.26, label=v, color=colors[i])
        ax.set_xticks(x, groups)
        ax.set_title(f"{LABELS[key]}: mean error")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Error at stations the model never saw, in a year it never saw (lower is better)")
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "mae_comparison.png", dpi=150)
    plt.close(fig)

    te, variants = preds["wg"]
    fell = te["fell"].to_numpy()
    fig, ax = plt.subplots(figsize=(5.5, 5))
    obs = te["wg_obs"].to_numpy()
    for name, c in (("raw forecast", "#9b968c"), ("ML correction", "#1f3a5f")):
        ax.scatter(obs[fell], variants[name][fell], s=3, alpha=0.25, color=c, label=name)
    lim = [0, max(30, float(np.nanmax(obs[fell])) if fell.any() else 30)]
    ax.plot(lim, lim, color="#1d1d1b", lw=1)
    ax.axvline(GUST_DANGER, color="#b8322a", lw=0.8, ls="--")
    ax.axhline(GUST_DANGER, color="#b8322a", lw=0.8, ls="--")
    ax.set_xlabel("Observed gust (m/s)")
    ax.set_ylabel("Forecast gust (m/s)")
    ax.set_title("Fell stations, test year: forecast vs observed")
    ax.legend(frameon=False, markerscale=4)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "gust_scatter_fell.png", dpi=150)
    plt.close(fig)

    lines = [
        "# Forecast correction: evaluation report",
        "",
        f"Model version {bundle['version']}, trained on {bundle['stations']} FMI stations, "
        f"data before {bundle['test_start']}. Test = the 12 months from {bundle['test_start']}, "
        "at stations held out of training (5-fold by station).",
        "",
        "| Target | Stations | Variant | MAE | Bias | RMSE | Danger gusts caught (POD) | False alarms (FAR) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in bundle["metrics"]:
        pod = r.get("danger_pod", "")
        far = r.get("danger_far", "")
        lines.append(
            f"| {LABELS[r['target']]} | {r['group']} | {r['variant']} | {r['mae']} | {r['bias']:+} | "
            f"{r['rmse']} | {pod} | {far} |"
        )
    lines += [
        "",
        f"Danger gust = observed hourly max gust >= {GUST_DANGER} m/s. POD = share of those hours the "
        "forecast also put at or above the threshold; FAR = share of forecast danger hours that did not happen.",
        "",
        f"Gust 10-90% band coverage on the test year: {bundle['gust_band_coverage_test_year']:.1%} "
        "(ideal 80%; final model, so stations were seen but the year was not).",
        "",
        "Limits: trained on short-lead archived forecasts, so errors that grow with lead time are not "
        "learned; stations are valleys, villages and a few fell tops, so terrain far outside their range "
        "is flagged as low confidence in the app.",
        "",
        "![MAE comparison](mae_comparison.png)",
        "",
        "![Gust scatter](gust_scatter_fell.png)",
    ]
    (REPORT_DIR / "evaluation.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
