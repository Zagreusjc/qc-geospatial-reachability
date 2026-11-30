# Planner Dashboard: Quezon City Reachability

An interactive demonstration of the thesis *Neural Distance Oracles for Geospatial Reachability: Graph Embedding and Metric Learning in Quezon City*. It uses the outputs the pipeline already produced. Nothing is retrained.

## How to run it

You need **Python 3.10 or 3.11**. Python 3.12 and newer will not install the project's pinned `torch==2.1.2`. Git is also needed. A GPU is not needed: everything runs on the CPU.

### 1. Get the code (first time only)

```
git clone https://github.com/Zagreusjc/qc-geospatial-reachability.git
cd qc-geospatial-reachability
git checkout dashboard
```

If you already have the repo, run `git fetch` and then `git checkout dashboard` instead.

### 2. Set up Python (first time only)

**Windows** (VS Code terminal, PowerShell):
```
py -3.10 -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
pip install -r app/requirements-dashboard.txt
```
If PowerShell blocks `activate`, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, then try again.

**Mac** (Terminal or the VS Code terminal):
```
python3.10 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
pip install -r app/requirements-dashboard.txt
```
If `python3.10` is not found, install Python 3.10 from python.org first.

### 3. Run it (every time)

Open the project folder in VS Code and open a terminal (**Terminal → New Terminal**). Activate the environment with `venv\Scripts\activate` on Windows or `source venv/bin/activate` on Mac, then run:
```
streamlit run app/app.py
```
The dashboard opens in the browser at `http://localhost:8501`. If Streamlit asks for an email the first time, press Enter to skip it. To stop the dashboard, press **Ctrl+C** in the terminal.

The first start takes a little longer while it converts the road shapes and assigns intersections to barangays. The results are saved in `app/cache/`, so later starts are faster. The map background needs an internet connection, but the calculations do not.

If you pull an update and the dashboard shows an error, stop it with Ctrl+C and start it again.

## Files it reads

| File | What it is |
|---|---|
| `data/processed/friction_weights.parquet` | Every road segment with W1, W2 (normalized EBC) and W3 |
| `data/processed/edges_scc.parquet` | Road shapes, used to draw routes |
| `data/processed/nodes_scc.parquet`, `node_index.parquet` | Intersection coordinates and their order in the embeddings |
| `data/processed/qc_barangays.gpkg` | PSA/NAMRIA barangay boundaries |
| `outputs/embeddings/Z_W1.npy`, `Z_W2.npy`, `Z_W3.npy` | Node2Vec+ embeddings |
| `outputs/models/C-W1-seed0.pt`, `C-W2-seed0.pt`, `C-W3-seed0.pt` | Trained order-aware Siamese oracles (79,233 parameters) |
| `outputs/tables/barangay_excess_isolation.csv` | Total and excess isolation per barangay |

## Tab 1: Route explorer

**1. Choose a trip.** Pick a start and end barangay and how road cost is measured:

| Option on screen | Weight in the paper |
|---|---|
| Travel time + busy-road penalty (recommended) | W3 = W1 × (1 + α × EBC), α = 1 |
| Travel time only | W1 = length ÷ JICA road-class speed (seconds) |
| Busy-road load only | W2 = normalized edge betweenness centrality |

Loyola Heights to Commonwealth uses the same two intersections as the sample simulation in Chapter IV (test row 28680). Any other pair uses the intersection nearest the centre of each barangay.

**2. Result.** Four numbers are shown:

- **Model estimate**: the trained oracle's answer, from one pass through the network.
- **Exact cost (Dijkstra)**: the true lowest cost on the road graph.
- **Difference**: how far the estimate is from the exact cost.
- **Route length**: the length of the exact route in km.

For the paper's example under W3, the estimate is 1,432.9 against an exact cost of 1,420.6, a difference of +0.87%.

**On the map:**

| Line | Meaning |
|---|---|
| Solid blue | **Chosen route.** The exact lowest-cost route (Dijkstra). |
| Dashed orange | **Oracle-guided route.** A search on the road graph where the oracle's estimate of the remaining cost to the destination decides which intersection to check next (A* search with the oracle as the guide). |
| Gray | **Other routes considered.** Found by making the roads of routes already found more expensive and searching again. Hover over a line to see its cost. |
| Dots (optional) | Intersections each search checked: blue for Dijkstra, orange for the oracle-guided search. This shows how much less of the city the guided search has to look at. |

**3. Road changes.** Click a road on the map to select it; it turns purple. Clicking on a drawn route selects that route's own road, not a side street at the same corner. Then choose one of three changes:

- **Block this road**: both directions are removed. On a divided road (separate carriageways, such as Commonwealth Avenue), the opposite carriageway alongside is closed too. Otherwise traffic would simply switch to the other side.
- **Make one-way**: only the direction you clicked is kept.
- **Make two-way**: the missing direction is added, copying the other direction's length, speed and EBC.

The routes update right away. **Reset all** undoes every change.

**Dijkstra vs. our oracle.** The table below the map compares four methods for the current trip: straight-line distance, the oracle estimate, Dijkstra, and the oracle-guided search. For each one it shows the cost, whether it gives a route, how many intersections were checked, and the time. The **Speed test** runs many random trips through both the oracle and Dijkstra and reports the speed-up, mean error and Spearman correlation on this computer's CPU.

## Tab 2: Barangay isolation map

- **How hard to reach (total isolation)**: the average oracle cost from a barangay's intersections to every other intersection in the city. Darker means harder to reach.
- **Roads add extra cost (excess isolation)**: the barangay's cost compared with trips of the same straight-line length elsewhere in the city. Red means the road network adds cost. Blue means the barangay is better connected than its location suggests.

Values come from `outputs/tables/barangay_excess_isolation.csv`: 1.01 billion oracle estimates, W3, seed 0. Escopa IV has no road intersections in the network and is left blank.

## Limits (please read before presenting)

- **Not real traffic.** Costs are structural: road-class speeds (JICA, 2015) and road load (EBC). They are not observed travel times or live congestion.
- **Road changes do not retrain the oracle.** After a change, Dijkstra and the oracle-guided search use the changed roads. The **model estimate still describes the original network**, and the dashboard shows a warning when roads have been changed. Updating the estimate itself would mean recomputing EBC and the labels, re-running Node2Vec+ and retraining.
- **EBC is not recomputed after a change.** A blocked road would shift load to other roads in reality. Here each road keeps its original EBC, and a new direction copies the other direction's value.
- **The oracle-guided route is not always the cheapest.** The oracle's estimate is not a strict lower bound, so the guided search can settle on a slightly costlier route. For the paper's example it checks about 18% as many intersections as Dijkstra, and its route costs about 6.6% more. The chosen route shown in blue is always the exact one.
- **Only the largest strongly connected component.** The 1,097 intersections (3.3%) outside it are not in the network and cannot be selected.
- **Quezon City only.** Roads in neighbouring cities are not included, so trips that would leave the city are not represented.
- **Times depend on the computer.** All timings in the dashboard are measured live on the machine running it, on the CPU.

## Code

| File | What it does |
|---|---|
| `app/engine.py` | Loads the data and the oracle. Contains Dijkstra, the oracle-guided search, alternative routes and the road-change logic. |
| `app/app.py` | The Streamlit dashboard: layout, maps and tables. |
| `app/cache/` | Created on the first run. It can be deleted safely. |
