"""Route engine for the planner dashboard.

Loads the thesis outputs (road graph, friction weights, Node2Vec+ embeddings,
trained oracle) and answers three kinds of questions:

  1. Oracle estimate     -- one forward pass of the trained oracle, O(1).
  2. Exact cost (Dijkstra) -- full shortest-path search on the road graph.
  3. Oracle-guided route -- A* search on the road graph, where the oracle's
     estimate of the remaining cost to the destination decides which
     intersection to expand next.

Road changes (block, one-way, two-way) only edit the road graph. Nothing is
retrained: Dijkstra and the oracle-guided search re-route on the edited graph,
while the oracle's own estimate still describes the ORIGINAL network.
"""
from __future__ import annotations

import heapq
import math
import os
import pickle
import sys
import time
from dataclasses import dataclass, field
from importlib import import_module
from pathlib import Path

import torch  # load before numpy/pandas (Windows DLL order, as in src/)
import numpy as np
import pandas as pd

APP_DIR = Path(__file__).resolve().parent
BASE_DIR = APP_DIR.parent
SRC_DIR = BASE_DIR / "src"
PROCESSED = BASE_DIR / "data" / "processed"
EMB_DIR = BASE_DIR / "outputs" / "embeddings"
MODELS_DIR = BASE_DIR / "outputs" / "models"
TABLES_DIR = BASE_DIR / "outputs" / "tables"
CACHE_DIR = APP_DIR / "cache"

sys.path.insert(0, str(SRC_DIR))
models_mod = import_module("06_models")

WEIGHTS = ["W1", "W2", "W3"]
# The thesis' best model for each condition (order-aware Siamese, seed 0).
RUN_IDS = {"W1": "C-W1-seed0", "W2": "C-W2-seed0", "W3": "C-W3-seed0"}

# Paper example (Chapter IV, sample simulation, test row 28680).
EXAMPLE_SOURCE = 24740  # Loyola Heights
EXAMPLE_TARGET = 24368  # Commonwealth

BLOCKED_COST = math.inf


def haversine_m(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    h = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6_371_000.0 * 2 * np.arctan2(np.sqrt(h), np.sqrt(1 - h))


# ---------------------------------------------------------------------------
# Data loading (done once; the dashboard caches the Network object)
# ---------------------------------------------------------------------------
class Network:
    """Road graph + coordinates + geometries + barangay lookup."""

    def __init__(self):
        fw = pd.read_parquet(PROCESSED / "friction_weights.parquet")
        # Collapse parallel edges: per (u, v) keep the cheapest key under W3.
        fw = fw.sort_values("W3").drop_duplicates(["u", "v"], keep="first")
        self.base: dict[int, dict[int, dict]] = {}
        for r in fw.itertuples(index=False):
            self.base.setdefault(int(r.u), {})[int(r.v)] = {
                "W1": float(r.W1), "W2": float(r.W2), "W3": float(r.W3),
                "length": float(r.length_m), "highway": str(r.highway),
                "ebc": float(r.ebc_norm), "key": int(r.key),
            }

        node_ids = pd.read_parquet(PROCESSED / "node_index.parquet")["node_id"].to_numpy()
        self.node_ids = node_ids                       # embedding row -> node id
        self.idx = {int(n): i for i, n in enumerate(node_ids)}  # node id -> row
        nodes = pd.read_parquet(PROCESSED / "nodes_scc.parquet", columns=["lon", "lat"])
        nodes = nodes.loc[node_ids]
        self.lat = nodes["lat"].to_numpy()
        self.lon = nodes["lon"].to_numpy()

        self.geoms = self._edge_geoms()
        self.node_brgy = self._node_barangays()
        self._build_edge_lookup()

    # -- road shapes in lat/lon, cached to app/cache --------------------------
    def _edge_geoms(self) -> dict:
        CACHE_DIR.mkdir(exist_ok=True)
        cache = CACHE_DIR / "edge_geoms.pkl"
        if cache.exists():
            with open(cache, "rb") as f:
                return pickle.load(f)
        import shapely
        from pyproj import Transformer

        edges = pd.read_parquet(PROCESSED / "edges_scc.parquet", columns=["geometry"]).reset_index()
        geoms = shapely.from_wkb(edges["geometry"].to_numpy())
        tr = Transformer.from_crs("EPSG:32651", "EPSG:4326", always_xy=True)
        out = {}
        for u, v, k, g in zip(edges["u"], edges["v"], edges["key"], geoms):
            xs, ys = np.asarray(g.coords).T
            lons, lats = tr.transform(xs, ys)
            out[(int(u), int(v), int(k))] = list(zip(np.round(lats, 6), np.round(lons, 6)))
        with open(cache, "wb") as f:
            pickle.dump(out, f)
        return out

    # -- which barangay each intersection falls in ---------------------------
    def _node_barangays(self) -> np.ndarray:
        cache = CACHE_DIR / "node_barangay.npy"
        if cache.exists():
            return np.load(cache, allow_pickle=True)
        import geopandas as gpd

        b = gpd.read_file(PROCESSED / "qc_barangays.gpkg", layer="barangays")[["adm4_name", "geometry"]]
        pts = gpd.GeoDataFrame(geometry=gpd.points_from_xy(self.lon, self.lat), crs="EPSG:4326")
        j = gpd.sjoin(pts, b, how="left", predicate="within")
        j = j[~j.index.duplicated()]
        names = j["adm4_name"].reindex(range(len(pts))).fillna("").to_numpy(dtype=object)
        np.save(cache, names, allow_pickle=True)
        return names

    def _build_edge_lookup(self):
        """Spatial index of every road segment's actual shape, so a click picks
        the road drawn under the cursor (not just the nearest midpoint)."""
        import shapely
        us, vs, lines = [], [], []
        self._coslat = math.cos(math.radians(14.65))
        for u, nbrs in self.base.items():
            for v, d in nbrs.items():
                g = self.geom(u, v, d)
                us.append(u); vs.append(v)
                lines.append(shapely.LineString([(lo * self._coslat, la) for la, lo in g]))
        self.e_u = np.array(us); self.e_v = np.array(vs)
        self.e_lines = np.array(lines, dtype=object)
        self.e_tree = shapely.STRtree(self.e_lines)
        self._eid = {(u, v): i for i, (u, v) in enumerate(zip(us, vs))}

    # -- helpers --------------------------------------------------------------
    def geom(self, u: int, v: int, data: dict) -> list:
        g = self.geoms.get((u, v, data.get("key", 0)))
        if g is None:  # added reverse edge (two-way) or missing: use reversed shape / straight line
            g = self.geoms.get((v, u, data.get("key", 0)))
            g = list(reversed(g)) if g else None
        if g is None:
            iu, iv = self.idx[u], self.idx[v]
            g = [(self.lat[iu], self.lon[iu]), (self.lat[iv], self.lon[iv])]
        return g

    def nearest_edge(self, lat: float, lon: float, prefer=(), snap_m: float = 25.0):
        """Road segment under a map click. When the click is within snap_m of a
        segment in `prefer` (the routes on screen), that segment wins, so a
        click on a route never picks a tiny side street at the same corner."""
        import shapely
        p = shapely.Point(lon * self._coslat, lat)
        if prefer:
            cand = self.e_tree.query(p.buffer(snap_m / 111_320))
            best = None
            for k in cand:
                if (int(self.e_u[k]), int(self.e_v[k])) in prefer:
                    d = float(self.e_lines[k].distance(p))
                    if best is None or d < best[0]:
                        best = (d, k)
            if best:
                k = best[1]
                return int(self.e_u[k]), int(self.e_v[k]), best[0] * 111_320
        i = int(self.e_tree.nearest(p))
        dist_m = float(self.e_lines[i].distance(p)) * 111_320
        return int(self.e_u[i]), int(self.e_v[i]), dist_m

    def twins(self, u: int, v: int, tol_m: float = 60.0) -> list:
        """The opposite carriageway of a divided road: links of the same road
        class running the other way alongside u -> v (within tol_m metres).
        Empty for ordinary two-way roads, whose reverse is simply v -> u."""
        if u in self.base.get(v, {}):
            return []
        import shapely
        hw = self.base[u][v]["highway"]
        iu, iv = self.idx[u], self.idx[v]
        dx = (self.lon[iv] - self.lon[iu]) * self._coslat
        dy = self.lat[iv] - self.lat[iu]
        n = math.hypot(dx, dy) or 1.0
        me = self.e_lines[self._eid[(u, v)]]
        tol = tol_m / 111_320
        out = []
        for k in self.e_tree.query(me.buffer(tol)):
            x, y = int(self.e_u[k]), int(self.e_v[k])
            if (x, y) == (u, v) or self.base[x][y]["highway"] != hw or x in self.base.get(y, {}):
                continue
            ix, iy = self.idx[x], self.idx[y]
            ex = (self.lon[iy] - self.lon[ix]) * self._coslat
            ey = self.lat[iy] - self.lat[ix]
            m = math.hypot(ex, ey) or 1.0
            if (dx * ex + dy * ey) / (n * m) > -0.8:      # must run the opposite way
                continue
            # must lie mostly alongside the selected link, not just touch its end
            if self.e_lines[k].intersection(me.buffer(tol)).length < 0.5 * min(self.e_lines[k].length, me.length):
                continue
            out.append((x, y))
        return out

    def barangay_node(self, name: str) -> int:
        """Intersection closest to the centre of a barangay's intersections."""
        rows = np.where(self.node_brgy == name)[0]
        clat, clon = self.lat[rows].mean(), self.lon[rows].mean()
        best = rows[np.argmin((self.lat[rows] - clat) ** 2 + (self.lon[rows] - clon) ** 2)]
        return int(self.node_ids[best])

    def barangays(self) -> list[str]:
        return sorted(n for n in set(self.node_brgy) if n)

    def road_name(self, u: int, v: int) -> str:
        d = self.base.get(u, {}).get(v) or self.base.get(v, {}).get(u) or {}
        return d.get("highway", "road").replace("_", " ")


# ---------------------------------------------------------------------------
# Road changes
# ---------------------------------------------------------------------------
@dataclass
class Edits:
    """Changes a planner made, stored as directed links removed / added.

    `added` also overrides a base link with the same (u, v), which is how the
    alternative-route search makes already-found roads more expensive."""
    removed: set = field(default_factory=set)      # {(u, v)}
    added: dict = field(default_factory=dict)      # {(u, v): data}
    log: list = field(default_factory=list)        # (action, u, v) for the panel
    twin_blocks: list = field(default_factory=list)  # opposite carriageways closed with a block

    def __post_init__(self):
        self.index()

    def copy(self) -> "Edits":
        return Edits(set(self.removed), dict(self.added), list(self.log), list(self.twin_blocks))

    def neighbors(self, net: Network, u: int):
        for v, d in net.base.get(u, {}).items():
            if (u, v) not in self.removed and (u, v) not in self.added:
                yield v, d
        for v, d in self._added_from.get(u, {}).items():
            if (u, v) not in self.removed:
                yield v, d

    def has(self, net: Network, u: int, v: int) -> bool:
        """Can you currently drive u -> v?"""
        if (u, v) in self.removed:
            return False
        return v in net.base.get(u, {}) or (u, v) in self.added

    def index(self):
        """Rebuild the per-node lookup of added links (call after changing `added`)."""
        self._added_from = {}
        for (a, b), d in self.added.items():
            self._added_from.setdefault(a, {})[b] = d
        return self

    def _copy_reverse(self, net: Network, a: int, b: int):
        # The new direction copies the opposite direction's attributes. Its EBC is
        # an approximation: exact EBC would need a full recomputation.
        src = net.base.get(b, {}).get(a)
        if src is None:
            raise ValueError("No road between these intersections")
        self.added[(a, b)] = dict(src, copied=True)

    def block(self, net: Network, u: int, v: int):
        """Close the road in both directions. On a divided road (separate
        carriageways) the opposite carriageway is closed too."""
        self.removed |= {(u, v), (v, u)}
        self.log.append(("Blocked", u, v))
        for x, y in net.twins(u, v):
            self.removed |= {(x, y), (y, x)}
            self.twin_blocks.append((x, y))
        self.index()

    def make_one_way(self, net: Network, u: int, v: int):
        """Allow travel u -> v only."""
        self.removed.add((v, u))
        self.removed.discard((u, v))
        if v not in net.base.get(u, {}) and (u, v) not in self.added:
            self._copy_reverse(net, u, v)
        self.log.append(("One-way", u, v))
        self.index()

    def make_two_way(self, net: Network, u: int, v: int):
        self.removed.discard((u, v)); self.removed.discard((v, u))
        for a, b in ((u, v), (v, u)):
            if b not in net.base.get(a, {}) and (a, b) not in self.added:
                self._copy_reverse(net, a, b)
        self.log.append(("Two-way", u, v))
        self.index()


# ---------------------------------------------------------------------------
# Oracle
# ---------------------------------------------------------------------------
class Oracle:
    def __init__(self, weight: str):
        self.weight = weight
        self.run_id = RUN_IDS[weight]
        ckpt = torch.load(MODELS_DIR / f"{self.run_id}.pt", map_location="cpu", weights_only=False)
        self.model = models_mod.build_model(ckpt["arch"])
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()
        self.mu, self.sigma = float(ckpt["mu"]), float(ckpt["sigma"])
        self.arch = ckpt["arch"]
        self.n_params = sum(p.numel() for p in self.model.parameters())
        self.Z = torch.from_numpy(np.load(EMB_DIR / f"Z_{weight}.npy").astype(np.float32))
        with torch.no_grad():  # the shared branch output of every intersection, computed once
            self.H = self.model.branch(self.Z)

    @torch.no_grad()
    def estimate(self, i_src: int, i_dst: int) -> float:
        return float(self.model(self.Z[[i_src]], self.Z[[i_dst]])) * self.sigma + self.mu

    @torch.no_grad()
    def to_target(self, i_dst: int) -> np.ndarray:
        """Estimated remaining cost from EVERY intersection to the destination."""
        ht = self.H[i_dst].expand(self.H.shape[0], -1)
        h = self.model.head(torch.cat([self.H, ht], dim=-1)).squeeze(-1).numpy() * self.sigma + self.mu
        return np.maximum(h, 0.0)


# ---------------------------------------------------------------------------
# Searches
# ---------------------------------------------------------------------------
@dataclass
class SearchResult:
    path: list
    cost: float
    explored: list          # intersections settled, in order
    seconds: float
    length_m: float = 0.0
    found: bool = True


def _search(net: Network, edits: Edits, s: int, t: int, weight: str, h=None) -> SearchResult:
    """Dijkstra (h=None) or A* with heuristic array h indexed by embedding row."""
    t0 = time.perf_counter()
    idx = net.idx
    hv = (lambda n: 0.0) if h is None else (lambda n: float(h[idx[n]]))
    g = {s: 0.0}
    prev = {}
    pq = [(hv(s), 0.0, s)]
    done = set()
    explored = []
    while pq:
        f, gs, u = heapq.heappop(pq)
        if u in done:
            continue
        done.add(u)
        explored.append(u)
        if u == t:
            break
        for v, d in edits.neighbors(net, u):
            ng = gs + d[weight]
            if ng < g.get(v, math.inf):
                g[v] = ng
                prev[v] = u
                heapq.heappush(pq, (ng + hv(v), ng, v))
    secs = time.perf_counter() - t0
    if t not in done:
        return SearchResult([], math.inf, explored, secs, found=False)
    path = [t]
    while path[-1] != s:
        path.append(prev[path[-1]])
    path.reverse()
    length = sum(_edge(net, edits, a, b)["length"] for a, b in zip(path[:-1], path[1:]))
    return SearchResult(path, g[t], explored, secs, length)


def _edge(net: Network, edits: Edits, a: int, b: int) -> dict:
    return edits.added.get((a, b)) or net.base[a][b]


def dijkstra(net, edits, s, t, weight) -> SearchResult:
    return _search(net, edits, s, t, weight)


def oracle_guided(net, edits, oracle: Oracle, s, t, weight) -> tuple[SearchResult, float]:
    t0 = time.perf_counter()
    h = oracle.to_target(net.idx[t])
    h_secs = time.perf_counter() - t0
    res = _search(net, edits, s, t, weight, h=h)
    res.seconds += h_secs
    return res, h_secs


def path_cost(net, edits, path, weight) -> float:
    return sum(_edge(net, edits, a, b)[weight] for a, b in zip(path[:-1], path[1:]))


def route_coords(net, edits, path) -> list:
    pts = []
    for a, b in zip(path[:-1], path[1:]):
        seg = net.geom(a, b, _edge(net, edits, a, b))
        pts.extend(seg if not pts else seg[1:])
    return pts


def alternatives(net, edits, s, t, weight, best_path, k=2, penalty=1.4) -> list:
    """Other candidate routes: re-run Dijkstra after making the roads of the
    routes already found more expensive, so the search is pushed onto different
    roads. Each candidate is later scored with its true (unpenalised) cost."""
    found = [best_path]
    pen_edges = set(zip(best_path[:-1], best_path[1:]))
    for _ in range(k):
        pe = edits.copy()
        for (a, b) in pen_edges:
            d = dict(_edge(net, edits, a, b))
            d[weight] *= penalty
            pe.added[(a, b)] = d
        r = _search(net, pe.index(), s, t, weight)
        if not r.found or r.path in found:
            break
        found.append(r.path)
        pen_edges |= set(zip(r.path[:-1], r.path[1:]))
    return found[1:]
