"""Planner dashboard for the Quezon City neural distance oracle.

Run from the project folder (VS Code terminal):
    streamlit run app/app.py
"""
from __future__ import annotations

import os
import time

import engine as E  # imports torch first (Windows DLL order)
import numpy as np
import pandas as pd
import streamlit as st
import folium
from streamlit_folium import st_folium
import branca.colormap as cm

st.set_page_config(page_title="QC Reachability Dashboard", layout="wide")

COST_TYPES = {
    "Travel time + busy-road penalty (recommended)": "W3",
    "Travel time only": "W1",
    "Busy-road load only": "W2",
}
UNITS = {"W1": "seconds", "W2": "load units", "W3": "cost units"}
BLUE, GRAY, ORANGE, RED, GREEN = "#2563eb", "#6b7280", "#ea580c", "#dc2626", "#16a34a"
QC_CENTER = [14.676, 121.044]
TILES = "OpenStreetMap"   # free, no API key (CARTO basemaps now need one)
ATTR = None


# ---------------------------------------------------------------------------
# Cached loading
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading the Quezon City road network...")
def load_network(engine_version):
    # engine_version (engine.py's last-modified time) makes Streamlit rebuild
    # the network whenever engine.py changes, instead of reusing a stale copy.
    return E.Network()


@st.cache_resource(show_spinner="Loading the trained oracle...")
def load_oracle(weight, engine_version):
    o = E.Oracle(weight)
    o.estimate(0, 1)  # warm-up, so the first timing shown is not inflated
    return o


@st.cache_data(show_spinner=False)
def load_isolation():
    import geopandas as gpd
    b = gpd.read_file(E.PROCESSED / "qc_barangays.gpkg", layer="barangays")[["adm4_name", "geometry"]]
    b["geometry"] = b.geometry.simplify(0.0001)
    x = pd.read_csv(E.TABLES_DIR / "barangay_excess_isolation.csv")
    g = b.merge(x, left_on="adm4_name", right_on="barangay_name", how="left")
    return g.to_json(), x


ENGINE_VERSION = os.path.getmtime(E.__file__)
net = load_network(ENGINE_VERSION)

if "edits" not in st.session_state:
    st.session_state.edits = E.Edits()
    st.session_state.selected = None   # (u, v) road picked on the map
    st.session_state.last_click = None
edits: E.Edits = st.session_state.edits


def swatch(color, dashed=False):
    style = (f"border-top:4px dashed {color};height:0" if dashed
             else f"background:{color};height:5px")
    return (f'<span style="display:inline-block;width:26px;{style};'
            f'vertical-align:middle;border-radius:2px"></span>')


def fmt(x, w):
    return f"{x:,.1f} {UNITS[w]}" if np.isfinite(x) else "no route"


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.markdown("### Quezon City Reachability Dashboard")
st.caption(
    "Structural travel cost on the road network (road class speeds and road load). "
    "This is **not** real-time traffic and not observed congestion."
)
tab_route, tab_iso = st.tabs(["Route explorer", "Barangay isolation map"])

# ===========================================================================
# TAB 1 - ROUTE EXPLORER
# ===========================================================================
with tab_route:
    left, right = st.columns([1, 2.2], gap="large")

    with left:
        st.markdown("**1. Choose a trip**")
        brgys = net.barangays()
        c1, c2 = st.columns(2)
        b_from = c1.selectbox("From barangay", brgys, index=brgys.index("Loyola Heights"))
        b_to = c2.selectbox("To barangay", brgys, index=brgys.index("Commonwealth"))
        cost_label = st.radio("How road cost is measured", list(COST_TYPES), index=0)
        w = COST_TYPES[cost_label]
        use_example = (b_from, b_to) == ("Loyola Heights", "Commonwealth")
        if use_example:
            s, t = E.EXAMPLE_SOURCE, E.EXAMPLE_TARGET
            st.caption("Using the same two intersections as the paper's sample simulation (Chapter IV).")
        else:
            s, t = net.barangay_node(b_from), net.barangay_node(b_to)
            st.caption("Using the intersection nearest the centre of each barangay.")

        st.markdown("**Show on map**")
        show_cands = st.checkbox("Other routes considered", value=True)
        show_explored = st.checkbox("Intersections each search checked", value=False)

    # -------------------------------------------------------------- compute
    oracle = load_oracle(w, ENGINE_VERSION)
    i_s, i_t = net.idx[s], net.idx[t]

    times = []
    for _ in range(20):  # median of 20 runs: one oracle query is too fast to time once
        t0 = time.perf_counter()
        est = oracle.estimate(i_s, i_t)
        times.append(time.perf_counter() - t0)
    est_ms = float(np.median(times)) * 1000

    exact = E.dijkstra(net, edits, s, t, w)
    guided, _ = E.oracle_guided(net, edits, oracle, s, t, w)
    cands = E.alternatives(net, edits, s, t, w, exact.path) if (show_cands and exact.found) else []
    straight = float(E.haversine_m(net.lat[i_s], net.lon[i_s], net.lat[i_t], net.lon[i_t]))
    drive_min = E.path_cost(net, edits, exact.path, "W1") / 60 if exact.found else float("nan")

    # -------------------------------------------------------------- results
    with left:
        st.markdown("**2. Result**")
        m1, m2 = st.columns(2)
        m1.metric(f"Model estimate ({UNITS[w]})", f"{est:,.1f}")
        m2.metric(f"Exact cost, Dijkstra ({UNITS[w]})", f"{exact.cost:,.1f}" if exact.found else "no route")
        diff = 100 * (est - exact.cost) / exact.cost if exact.found else float("nan")
        m3, m4 = st.columns(2)
        m3.metric("Difference", f"{diff:+.2f}%" if np.isfinite(diff) else "-")
        m4.metric("Route length", f"{exact.length_m / 1000:.2f} km" if exact.found else "-")
        if exact.found:
            st.caption(f"Travel time along the exact route at JICA road-class speeds: about {drive_min:.1f} min.")
        if edits.log:
            st.warning(
                "Roads were changed. Dijkstra and the oracle-guided search use the changed roads. "
                "The model estimate still describes the original network, because the oracle "
                "is not retrained."
            )

    with right:
        # ---------------------------------------------------------- the map
        fmap = folium.Map(location=[(net.lat[i_s] + net.lat[i_t]) / 2, (net.lon[i_s] + net.lon[i_t]) / 2],
                          zoom_start=14, tiles=TILES, attr=ATTR, prefer_canvas=True)

        if show_explored:
            step = 4
            for res, color, name in ((exact, BLUE, "Dijkstra"), (guided, ORANGE, "Oracle-guided")):
                fg = folium.FeatureGroup(name=f"Checked by {name}")
                for n in res.explored[::step]:
                    i = net.idx[n]
                    folium.CircleMarker([net.lat[i], net.lon[i]], radius=1.5, color=color,
                                        fill=True, fill_opacity=0.5, weight=0).add_to(fg)
                fg.add_to(fmap)

        for k, p in enumerate(cands, 1):
            c = E.path_cost(net, edits, p, w)
            folium.PolyLine(E.route_coords(net, edits, p), color=GRAY, weight=4, opacity=0.6,
                            tooltip=f"Route considered #{k}: {fmt(c, w)}").add_to(fmap)
        if exact.found:
            folium.PolyLine(E.route_coords(net, edits, exact.path), color=BLUE, weight=6, opacity=0.9,
                            tooltip=f"Chosen route (exact, Dijkstra): {fmt(exact.cost, w)}").add_to(fmap)
        if guided.found:
            folium.PolyLine(E.route_coords(net, edits, guided.path), color=ORANGE, weight=3, opacity=1,
                            dash_array="8 6",
                            tooltip=f"Oracle-guided route: {fmt(guided.cost, w)}").add_to(fmap)

        for i, name, color in ((i_s, f"Start: {b_from}", GREEN), (i_t, f"End: {b_to}", RED)):
            folium.CircleMarker([net.lat[i], net.lon[i]], radius=9, color="#ffffff", weight=3,
                                fill=True, fill_color=color, fill_opacity=1, tooltip=name).add_to(fmap)

        # changed roads
        for action, u, v in edits.log:
            d = net.base.get(u, {}).get(v) or net.base.get(v, {}).get(u)
            g = net.geom(u, v, d) if v in net.base.get(u, {}) else list(reversed(net.geom(v, u, d)))
            mid = g[len(g) // 2]
            color = {"Blocked": RED, "One-way": ORANGE, "Two-way": GREEN}[action]
            folium.PolyLine(g, color=color, weight=8, opacity=0.9, tooltip=action).add_to(fmap)
            label = {"Blocked": "✖", "One-way": "→", "Two-way": "⇄"}[action]
            folium.Marker(mid, tooltip=f"{action}: {net.road_name(u, v)} road", icon=folium.DivIcon(
                html=f'<div style="font-size:16px;font-weight:700;color:{color};'
                     f'transform:translate(-5px,-11px)">{label}</div>')).add_to(fmap)

        for x, y in edits.twin_blocks:  # other carriageway of a divided road, closed together
            folium.PolyLine(net.geom(x, y, net.base[x][y]), color=RED, weight=8, opacity=0.9,
                            tooltip="Blocked (other side of the divided road)").add_to(fmap)

        if st.session_state.selected:
            u, v = st.session_state.selected
            d = net.base.get(u, {}).get(v) or net.base.get(v, {}).get(u)
            g = net.geom(u, v, d) if v in net.base.get(u, {}) else list(reversed(net.geom(v, u, d)))
            folium.PolyLine(g, color="#a855f7", weight=10, opacity=0.8, tooltip="Selected road").add_to(fmap)

        bounds_pts = E.route_coords(net, edits, exact.path) if exact.found else []
        bounds_pts += [(net.lat[i_s], net.lon[i_s]), (net.lat[i_t], net.lon[i_t])]
        for p in cands + ([guided.path] if guided.found else []):
            for n in p[::10]:
                bounds_pts.append((net.lat[net.idx[n]], net.lon[net.idx[n]]))
        la, lo = zip(*bounds_pts)
        fmap.fit_bounds([[min(la), min(lo)], [max(la), max(lo)]], padding=(20, 20))

        st.caption("Click any road on the map to select it, then choose a change below.")
        out = st_folium(fmap, height=560, use_container_width=True,
                        returned_objects=["last_clicked", "last_object_clicked"], key="route_map")

        obj_click = (out or {}).get("last_object_clicked")
        map_click = (out or {}).get("last_clicked")
        on_line = bool(obj_click) and obj_click != st.session_state.get("last_obj")
        click = obj_click if on_line else map_click
        if click and click != st.session_state.last_click:
            st.session_state.last_click = click
            st.session_state.last_obj = obj_click
            on_screen = set()
            for p in [exact.path, guided.path] + cands:
                on_screen |= set(zip(p[:-1], p[1:]))
            # A click on a drawn route snaps to that route's road; a click on the
            # background picks the road under the cursor.
            u, v, dist_m = net.nearest_edge(click["lat"], click["lng"], prefer=on_screen,
                                            snap_m=150 if on_line else 25)
            if dist_m < 150:
                st.session_state.selected = (u, v)
                st.rerun()

        st.markdown(
            f'{swatch(BLUE)} chosen route (exact, Dijkstra) &nbsp;&nbsp; '
            f'{swatch(ORANGE, dashed=True)} oracle-guided route &nbsp;&nbsp; '
            f'{swatch(GRAY)} other routes considered &nbsp;&nbsp; '
            f'{swatch(RED)} blocked'
            + (f' &nbsp;|&nbsp; dots: <span style="color:{BLUE}">●</span> checked by Dijkstra, '
               f'<span style="color:{ORANGE}">●</span> checked by oracle-guided search (1 dot ≈ 4 intersections)'
               if show_explored else ''),
            unsafe_allow_html=True)

    # -------------------------------------------------------------- road changes
    with left:
        st.markdown("**3. Road changes**")
        sel = st.session_state.selected
        if sel:
            u, v = sel
            fwd, back = edits.has(net, u, v), edits.has(net, v, u)
            now = "two-way" if (fwd and back) else ("one-way" if (fwd or back) else "blocked")
            st.write(f"Selected: **{net.road_name(u, v)}** road, currently **{now}**.")
            if net.twins(u, v):
                st.caption("This is one side of a divided road. Blocking it also closes the other side.")
            b1, b2, b3 = st.columns(3)
            if b1.button("Block this road", width="stretch"):
                edits.block(net, u, v); st.session_state.selected = None; st.rerun()
            if b2.button("Make one-way", width="stretch", help="Keeps the direction you selected"):
                try:
                    edits.make_one_way(net, u, v)
                except ValueError as e:
                    st.error(str(e))
                st.session_state.selected = None; st.rerun()
            if b3.button("Make two-way", width="stretch"):
                edits.make_two_way(net, u, v); st.session_state.selected = None; st.rerun()
        else:
            st.caption("No road selected.")

        if edits.log:
            for action, u, v in edits.log:
                st.write(f"• {action}: {net.road_name(u, v)} road")
        if st.button("Reset all", disabled=not edits.log):
            st.session_state.edits = E.Edits(); st.session_state.selected = None; st.rerun()

    # -------------------------------------------------------------- comparison
    st.markdown("---")
    st.markdown("**Dijkstra vs. our oracle, for this trip**")
    rows = [
        {"Method": "Straight-line distance", "Cost": f"{straight:,.0f} m",
         "Gives a route?": "No", "Intersections checked": "0", "Time": "-"},
        {"Method": f"Oracle estimate ({oracle.run_id}, {oracle.n_params:,} parameters)",
         "Cost": fmt(est, w), "Gives a route?": "No", "Intersections checked": "0",
         "Time": f"{est_ms:.2f} ms"},
        {"Method": "Dijkstra (exact)", "Cost": fmt(exact.cost, w), "Gives a route?": "Yes",
         "Intersections checked": f"{len(exact.explored):,}", "Time": f"{exact.seconds * 1000:.0f} ms"},
        {"Method": "Oracle-guided search", "Cost": fmt(guided.cost, w), "Gives a route?": "Yes",
         "Intersections checked": f"{len(guided.explored):,}", "Time": f"{guided.seconds * 1000:.0f} ms"},
    ]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    if exact.found and guided.found:
        st.caption(
            f"The oracle-guided search checked {len(guided.explored):,} intersections instead of "
            f"{len(exact.explored):,} ({100 * len(guided.explored) / len(exact.explored):.0f}%), and its route "
            f"costs {100 * (guided.cost / exact.cost - 1):.1f}% more than the exact route. "
            "Times are on this computer's CPU."
        )

    with st.expander("Speed test: many trips at once"):
        n = st.slider("Number of random trips", 20, 300, 100, step=20)
        if st.button("Run speed test"):
            rng = np.random.default_rng(0)
            pairs = rng.integers(0, len(net.node_ids), size=(n, 2))
            import torch
            t0 = time.perf_counter()
            with torch.no_grad():
                pred = oracle.model(oracle.Z[pairs[:, 0]], oracle.Z[pairs[:, 1]]).numpy() * oracle.sigma + oracle.mu
            t_or = time.perf_counter() - t0
            prog = st.progress(0.0, text="Running Dijkstra...")
            true = np.empty(n); t0 = time.perf_counter()
            for k, (a, b) in enumerate(pairs):
                true[k] = E.dijkstra(net, E.Edits(), int(net.node_ids[a]), int(net.node_ids[b]), w).cost
                prog.progress((k + 1) / n)
            t_dj = time.perf_counter() - t0
            prog.empty()
            from scipy.stats import spearmanr
            c1, c2, c3 = st.columns(3)
            c1.metric(f"Oracle, {n} trips", f"{t_or * 1000:.1f} ms")
            c2.metric(f"Dijkstra, {n} trips", f"{t_dj:.1f} s")
            c3.metric("Oracle is faster by", f"{t_dj / max(t_or, 1e-9):,.0f}×")
            st.caption(
                f"Mean error {np.mean(np.abs(pred - true)):,.1f} {UNITS[w]} "
                f"({100 * np.mean(np.abs(pred - true) / true):.2f}% of the exact cost); "
                f"rank agreement (Spearman) {spearmanr(pred, true).statistic:.4f}. "
                "Original road network, CPU only."
            )

# ===========================================================================
# TAB 2 - BARANGAY ISOLATION MAP
# ===========================================================================
with tab_iso:
    gj, iso = load_isolation()
    left2, right2 = st.columns([1, 2.2], gap="large")
    with left2:
        mode = st.radio("Show", ["How hard to reach (total isolation)",
                                 "Roads add extra cost (excess isolation)"])
        excess = mode.startswith("Roads")
        if excess:
            st.info(
                "Compares each barangay with trips of the same straight-line length elsewhere in "
                "the city. **Red**: the roads make trips cost more than expected. **Blue**: better "
                "connected than expected. This separates road-network problems from simply being far away."
            )
        else:
            st.info(
                "Average estimated cost from a barangay's intersections to every other intersection "
                "in the city. **Darker** means harder to reach. Barangays at the city's edge score "
                "high partly because of their location."
            )
        if excess:
            top = iso.nsmallest(5, "excess_rank")[["barangay_name", "excess_pct"]]
            bot = iso.nlargest(5, "excess_rank")[["barangay_name", "excess_pct"]]
            st.markdown("**Roads add the most cost**")
            st.dataframe(top.rename(columns={"barangay_name": "Barangay", "excess_pct": "Extra cost %"})
                         .style.format({"Extra cost %": "{:+.1f}%"}), hide_index=True, width="stretch")
            st.markdown("**Better connected than expected**")
            st.dataframe(bot.rename(columns={"barangay_name": "Barangay", "excess_pct": "Extra cost %"})
                         .style.format({"Extra cost %": "{:+.1f}%"}), hide_index=True, width="stretch")
        else:
            top = iso.nsmallest(5, "isolation_rank")[["barangay_name", "mean_isolation_score"]]
            st.markdown("**Hardest to reach**")
            st.dataframe(top.rename(columns={"barangay_name": "Barangay", "mean_isolation_score": "Avg. cost"})
                         .style.format({"Avg. cost": "{:,.0f}"}), hide_index=True, width="stretch")
        st.caption("From 1.01 billion oracle estimates (order-aware Siamese, combined cost W3, seed 0). "
                   "Escopa IV has no road intersections in the network and is left blank.")

    with right2:
        col = "excess_pct" if excess else "mean_isolation_score"
        vals = iso[col]
        if excess:
            m = float(max(abs(vals.min()), abs(vals.max())))
            cmap = cm.LinearColormap(["#2166ac", "#92c5de", "#f7f7f7", "#f4a582", "#b2182b"],
                                     vmin=-m, vmax=m, caption="Extra cost vs. expected (%)")
        else:
            cmap = cm.LinearColormap(["#eff3ff", "#9ecae1", "#3182bd", "#08306b"],
                                     vmin=float(vals.min()), vmax=float(vals.max()),
                                     caption="Average cost to the rest of the city")
        imap = folium.Map(location=QC_CENTER, zoom_start=12, tiles=TILES, attr=ATTR)

        def style(f):
            v = f["properties"].get(col)
            return {"fillColor": cmap(v) if v is not None else "#d1d5db", "color": "#ffffff",
                    "weight": 0.8, "fillOpacity": 0.8}

        folium.GeoJson(
            gj, style_function=style,
            tooltip=folium.GeoJsonTooltip(fields=["adm4_name", "mean_isolation_score", "excess_pct"],
                                          aliases=["Barangay", "Avg. cost", "Extra cost %"],
                                          localize=True),
        ).add_to(imap)
        cmap.add_to(imap)
        st_folium(imap, height=620, use_container_width=True, returned_objects=[], key="iso_map")
