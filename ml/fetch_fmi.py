"""Download hourly FMI station observations for all of Finland, one month per request.

Usage:  uv run --group ml python ml/fetch_fmi.py

Parameters: TA_PT1H_AVG (temperature, C), WS_PT1H_AVG (mean wind, m/s), WG_PT1H_MAX (max gust, m/s).
Data: Finnish Meteorological Institute open data, CC BY 4.0.
Writes one parquet per month to data/ml/raw/fmi/. Already downloaded months are skipped.
"""

from __future__ import annotations

import datetime as dt
import re
import sys
import time
import xml.etree.ElementTree as ET

import httpx
import pandas as pd

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from common import PERIOD_END, PERIOD_START, RAW_FMI, UA, write_parquet_atomic  # noqa: E402

WFS = "https://opendata.fmi.fi/wfs"
QUERY = "fmi::observations::weather::hourly::multipointcoverage"
PARAMS = ["TA_PT1H_AVG", "WS_PT1H_AVG", "WG_PT1H_MAX"]


def parse(xml_text: str) -> pd.DataFrame:
    root = ET.fromstring(xml_text)
    gml = "{http://www.opengis.net/gml/3.2}"
    target = "{http://xml.fmi.fi/namespace/om/atmosphericfeatures/1.1}"
    xlink = "{http://www.w3.org/1999/xlink}href"

    points = {}
    for pt in root.iter(f"{gml}Point"):
        pos = pt.find(f"{gml}pos")
        if pos is not None:
            lat, lon = (float(x) for x in pos.text.split()[:2])
            points[pt.get(f"{gml}id")] = (lat, lon)
    stations: dict[str, tuple[str, str]] = {}
    for loc in root.iter(f"{target}Location"):
        fmisid = loc.findtext(f"{gml}identifier")
        name = next(
            (n.text for n in loc.findall(f"{gml}name") if n.get("codeSpace", "").endswith("/name")),
            "",
        )
        ref = loc.find(f"{target}representativePoint")
        if ref is None or fmisid is None:
            continue
        lat, lon = points[ref.get(xlink).lstrip("#")]
        stations[f"{lat:.5f} {lon:.5f}"] = (fmisid, name)

    positions = root.find(".//{http://www.opengis.net/gmlcov/1.0}positions")
    tuples = root.find(f".//{gml}doubleOrNilReasonTupleList")
    if positions is None or tuples is None or not positions.text.strip():
        return pd.DataFrame(
            columns=["time", "lat", "lon", "t_obs", "ws_obs", "wg_obs", "fmisid", "station"]
        )
    p = positions.text.split()
    v = [float(x) if x.lower() != "nan" else float("nan") for x in tuples.text.split()]
    k = len(PARAMS)
    df = pd.DataFrame(
        {
            "time": [int(x) for x in p[2::3]],
            "lat": [float(x) for x in p[0::3]],
            "lon": [float(x) for x in p[1::3]],
            "t_obs": v[0::k],
            "ws_obs": v[1::k],
            "wg_obs": v[2::k],
        }
    )
    keys = df["lat"].map("{:.5f}".format) + " " + df["lon"].map("{:.5f}".format)
    lookup = keys.map(lambda key: stations.get(key, ("", "")))
    df["fmisid"] = lookup.str[0]
    df["station"] = lookup.str[1]
    return df


def month_starts(a: dt.date, b: dt.date):
    d = a.replace(day=1)
    while d <= b:
        yield d
        d = (d + dt.timedelta(days=32)).replace(day=1)


def fetch_range(start: dt.datetime, end: dt.datetime, client: httpx.Client) -> pd.DataFrame:
    params = {
        "service": "WFS",
        "version": "2.0.0",
        "request": "getFeature",
        "storedquery_id": QUERY,
        "bbox": "19,59.5,32,70.2",
        "starttime": start.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "endtime": end.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "parameters": ",".join(PARAMS),
    }
    for attempt in range(5):
        r = client.get(WFS, params=params, timeout=300)
        if r.status_code == 200:
            return parse(r.text)
        msg = re.sub(r"\s+", " ", r.text)[:300]
        print(f"  HTTP {r.status_code}: {msg}; retry {attempt + 1}", flush=True)
        time.sleep(10 * (attempt + 1))
    raise RuntimeError(f"FMI request failed for {start}..{end}")


def main() -> None:
    from concurrent.futures import ThreadPoolExecutor

    months = [
        m
        for m in month_starts(PERIOD_START, PERIOD_END)
        if not (RAW_FMI / f"{m:%Y-%m}.parquet").exists()
    ]

    def one_month(m: dt.date) -> str:
        nxt = (m + dt.timedelta(days=32)).replace(day=1)
        parts = []
        with httpx.Client(headers=UA) as client:
            a = m
            while a < nxt:  # week-sized requests: FMI answers these quickly
                b = min(a + dt.timedelta(days=7), nxt)
                s = dt.datetime.combine(a, dt.time(0), dt.UTC)
                e = dt.datetime.combine(b, dt.time(0), dt.UTC) - dt.timedelta(hours=1)
                parts.append(fetch_range(s, e, client))
                a = b
        df = pd.concat(parts, ignore_index=True)
        write_parquet_atomic(df, RAW_FMI / f"{m:%Y-%m}.parquet")
        return f"{m:%Y-%m}: {len(df):,} rows, {df['fmisid'].nunique()} stations"

    with ThreadPoolExecutor(max_workers=4) as pool:
        for line in pool.map(one_month, months):
            print(line, flush=True)


if __name__ == "__main__":
    main()
