"""Join FMI observations with archived forecasts and build features + targets.

Usage:  uv run --group ml python ml/build_dataset.py
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from common import DATASET, RAW_FC, RAW_FMI, STATIONS, read_parquets  # noqa: E402

from hikesafe.engine.correction.features import (  # noqa: E402
    FEATURE_NAMES,
    FORECAST_VARS,
    build_matrix,
)

TERRAIN_KEYS = ("lat", "ele", "rel_1km", "rel_3km", "rugged_3km", "above_treeline")


def main() -> None:
    st = pd.read_parquet(STATIONS)
    keep = set(st["fmisid"])
    obs = read_parquets(RAW_FMI)
    obs = obs[obs["fmisid"].isin(keep)][["fmisid", "time", "t_obs", "ws_obs", "wg_obs"]]
    fc = read_parquets(RAW_FC)
    df = fc.merge(obs, on=["fmisid", "time"], how="inner").sort_values(["fmisid", "time"])

    parts = []
    for fmisid, g in df.groupby("fmisid", sort=False):
        s = st[st["fmisid"] == fmisid].iloc[0]
        terrain = {k: float(s[k]) for k in TERRAIN_KEYS}
        X = build_matrix(
            {v: g[v].to_numpy(dtype=float) for v in FORECAST_VARS}, g["time"].to_numpy(), terrain
        )
        out = pd.DataFrame(X, columns=FEATURE_NAMES)
        out["fmisid"] = fmisid
        out["station"] = s["station"]
        out["time"] = g["time"].to_numpy()
        for col in ("t_obs", "ws_obs", "wg_obs"):
            out[col] = g[col].to_numpy()
        parts.append(out)
    data = pd.concat(parts, ignore_index=True)
    data["res_t"] = data["t_obs"] - data["fc_t"]
    data["res_ws"] = data["ws_obs"] - data["fc_ws"]
    data["res_wg"] = data["wg_obs"] - data["fc_wg"]
    data.to_parquet(DATASET, index=False)
    print(f"{len(data):,} station-hours from {data['fmisid'].nunique()} stations")
    for k in ("t", "ws", "wg"):
        r = data[f"res_{k}"]
        print(
            f"  {k}: raw forecast bias {np.nanmean(r):+.2f}, MAE {np.nanmean(np.abs(r)):.2f}, n={r.notna().sum():,}"
        )


if __name__ == "__main__":
    main()
