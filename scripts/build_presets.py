"""Build preset routes from OpenStreetMap hiking route relations.

Usage:  uv run python scripts/build_presets.py

Downloads each relation from the OSM API, stitches its ways into one continuous line, and writes
src/hikesafe/data/presets.json. Route data (c) OpenStreetMap contributors, ODbL.
"""

from __future__ import annotations

import json
from pathlib import Path

import httpx

from hikesafe.engine.geo import haversine_m

OUT = Path(__file__).resolve().parents[1] / "src" / "hikesafe" / "data" / "presets.json"
UA = {"User-Agent": "hikesafe/0.1 (university project)"}

PRESETS = [
    {
        "id": "hetta-pallas",
        "relation": 1444449,
        "name": "Hetta-Pallas trail",
        "area": "Pallas-Yllastunturi National Park",
        "description": "Classic fell traverse (about 50-55 km), usually walked over 3-4 days. "
        "Long sections above the tree line.",
        "reverse": False,
        # The relation includes side branches (huts, parking); take the shortest path through
        # its trail network between these two points instead of stitching members in order.
        "path_between": [(68.0465, 24.0620), (68.3800, 23.6400)],
        "labels": [
            {"name": "Pallas", "lat": 68.0465, "lon": 24.0620},
            {"name": "Taivaskero", "lat": 68.0700, "lon": 24.0300},
            {"name": "Hetta", "lat": 68.3800, "lon": 23.6400},
        ],
    },
    {
        "id": "pieni-karhunkierros",
        "relation": 1632296,
        "name": "Pieni Karhunkierros",
        "area": "Oulanka National Park",
        "description": "12 km forest loop from Juuma with river canyons and suspension bridges. "
        "Sheltered, no open fell sections.",
        "reverse": False,
        "path_between": None,
        "labels": [],
    },
]


def fetch_relation(rel_id: int) -> dict:
    url = f"https://api.openstreetmap.org/api/0.6/relation/{rel_id}/full.json"
    r = httpx.get(url, headers=UA, timeout=120)
    r.raise_for_status()
    return r.json()


def stitch(data: dict, rel_id: int) -> list[tuple[float, float]]:
    nodes = {e["id"]: (e["lat"], e["lon"]) for e in data["elements"] if e["type"] == "node"}
    ways = {e["id"]: e["nodes"] for e in data["elements"] if e["type"] == "way"}
    rel = next(e for e in data["elements"] if e["type"] == "relation" and e["id"] == rel_id)
    seq = [ways[m["ref"]] for m in rel["members"] if m["type"] == "way" and m["ref"] in ways]

    line: list[int] = list(seq[0])
    # orient the first way so it connects to the second
    if len(seq) > 1 and line[0] in (seq[1][0], seq[1][-1]):
        line.reverse()
    for w in seq[1:]:
        end = line[-1]
        if w[0] == end:
            line += w[1:]
        elif w[-1] == end:
            line += list(reversed(w))[1:]
        else:  # a gap: pick the orientation whose start is nearest to our end
            e = nodes[end]
            d0 = haversine_m(*e, *nodes[w[0]])
            d1 = haversine_m(*e, *nodes[w[-1]])
            line += w if d0 <= d1 else list(reversed(w))
    return [nodes[n] for n in line]


def shortest_path(
    data: dict, a: tuple[float, float], b: tuple[float, float]
) -> list[tuple[float, float]]:
    """Dijkstra over the relation's ways, from the node nearest `a` to the node nearest `b`."""
    import heapq

    nodes = {e["id"]: (e["lat"], e["lon"]) for e in data["elements"] if e["type"] == "node"}
    graph: dict[int, list[tuple[int, float]]] = {}
    for e in data["elements"]:
        if e["type"] != "way":
            continue
        for u, v in zip(e["nodes"], e["nodes"][1:], strict=False):
            d = haversine_m(*nodes[u], *nodes[v])
            graph.setdefault(u, []).append((v, d))
            graph.setdefault(v, []).append((u, d))
    src = min(graph, key=lambda n: haversine_m(*nodes[n], *a))
    dst = min(graph, key=lambda n: haversine_m(*nodes[n], *b))
    dist = {src: 0.0}
    prev: dict[int, int] = {}
    heap = [(0.0, src)]
    while heap:
        d, u = heapq.heappop(heap)
        if u == dst:
            break
        if d > dist.get(u, float("inf")):
            continue
        for v, w in graph[u]:
            nd = d + w
            if nd < dist.get(v, float("inf")):
                dist[v], prev[v] = nd, u
                heapq.heappush(heap, (nd, v))
    if dst not in dist:
        raise RuntimeError("The two endpoints are not connected in this relation.")
    path = [dst]
    while path[-1] != src:
        path.append(prev[path[-1]])
    return [nodes[n] for n in reversed(path)]


def derive_summit_out_and_back(traverse: dict, search_km: float = 10.0) -> dict:
    """Day hike: from the Pallas end of the traverse to its highest point within `search_km`, and back.

    The summit is found from terrain elevation (Copernicus GLO-90 via Open-Meteo), not hard-coded.
    """
    pts = traverse["points"]
    upto, dist = [pts[0]], 0.0
    for a, b in zip(pts, pts[1:], strict=False):
        dist += haversine_m(*a, *b)
        if dist > search_km * 1000:
            break
        upto.append(b)
    eles: list[float] = []
    for i in range(0, len(upto), 100):
        batch = upto[i : i + 100]
        r = httpx.get(
            "https://api.open-meteo.com/v1/elevation",
            params={
                "latitude": ",".join(f"{lat:.5f}" for lat, _ in batch),
                "longitude": ",".join(f"{lon:.5f}" for _, lon in batch),
            },
            headers=UA,
            timeout=60,
        )
        r.raise_for_status()
        eles += r.json()["elevation"]
    top = max(range(len(upto)), key=lambda i: eles[i])
    out_leg = upto[: top + 1]
    line = out_leg + list(reversed(out_leg))[1:]
    length = sum(haversine_m(*a, *b) for a, b in zip(line, line[1:], strict=False))
    lat, lon = upto[top]
    print(f"summit: {eles[top]:.0f} m at {lat:.4f},{lon:.4f}, {length / 1000:.1f} km out and back")
    return {
        "id": "pallas-taivaskero",
        "name": "Pallas fells out and back",
        "area": "Pallas-Yllastunturi National Park",
        "description": "Day hike from Pallas along the Hetta-Pallas trail to its highest point, "
        "near Taivaskero, and back. Mostly above the tree line: very exposed to wind.",
        "length_km": round(length / 1000, 1),
        "osm_relation": traverse["osm_relation"],
        "labels": [
            {"name": "Pallas", "lat": line[0][0], "lon": line[0][1]},
            {"name": f"Turnaround near Taivaskero ({eles[top]:.0f} m)", "lat": lat, "lon": lon},
        ],
        "points": [[round(a, 6), round(b, 6)] for a, b in line],
    }


def main() -> None:
    out = []
    for p in PRESETS:
        data = fetch_relation(p["relation"])
        if p["path_between"]:
            coords = shortest_path(data, *p["path_between"])
        else:
            coords = stitch(data, p["relation"])
        if p["reverse"]:
            coords.reverse()
        length = sum(haversine_m(*a, *b) for a, b in zip(coords, coords[1:], strict=False))
        out.append(
            {
                "id": p["id"],
                "name": p["name"],
                "area": p["area"],
                "description": p["description"],
                "length_km": round(length / 1000, 1),
                "osm_relation": p["relation"],
                "labels": p["labels"],
                "points": [[round(lat, 6), round(lon, 6)] for lat, lon in coords],
            }
        )
        print(f"{p['name']}: {len(coords)} points, {length / 1000:.1f} km")
    out.append(derive_summit_out_and_back(out[0]))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(
        json.dumps({"attribution": "(c) OpenStreetMap contributors, ODbL", "routes": out}),
        encoding="utf-8",
    )
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
