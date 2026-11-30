"""Shared surface transitions, route baselines, Jones agents and network metrics."""

from collections import defaultdict, deque
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import heapq
import itertools
import json
import math
from time import perf_counter

from numba import njit
import networkx as nx
import numpy as np
from scipy.ndimage import distance_transform_edt, label as label_components
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from skimage.filters import threshold_otsu
from skimage.morphology import convex_hull_image, skeletonize

from lunar_surface import CONNECTIVITY, terminal_issues


RESERVE_RADIUS_CELLS = 2
RESERVE_COST_FACTOR = 2.0


def edge(u, v):
    return (int(u), int(v)) if u < v else (int(v), int(u))


def path_edges(path):
    return {edge(u, v) for u, v in zip(path[:-1], path[1:])}


class Surface:
    def __init__(self, prepared, blocked=None, cost=None, equal_weights=False):
        self.prepared = prepared
        self.blocked = prepared.arrays["blocked"] if blocked is None else blocked
        self.allowed = self.blocked == 0
        self.cost = prepared.arrays["cost"] if cost is None else cost
        self.shape = self.allowed.shape
        self.h, self.w = self.shape
        self.size = self.h * self.w
        self.cell = prepared.affine.a
        self.terminals = [dict(t, weight=1.0 if equal_weights else t["weight"]) for t in prepared.terminals]
        self.nodes = [self.node(t["row"], t["col"]) for t in self.terminals]
        self.issues = terminal_issues(self.blocked, self.terminals)
        self._graphs = None
        self.min_weight = float(self.cost[self.allowed].min()) if self.allowed.any() else 1.0

    def node(self, row, col):
        return row * self.w + col

    def valid(self, u, v):
        if not (0 <= u < self.size and 0 <= v < self.size):
            return False
        r, c = divmod(u, self.w)
        nr, nc = divmod(v, self.w)
        dr, dc = abs(nr - r), abs(nc - c)
        if max(dr, dc) != 1 or not (self.allowed[r, c] and self.allowed[nr, nc]):
            return False
        return not (dr and dc) or (self.allowed[r, nc] and self.allowed[nr, c])

    def length(self, u, v):
        r, c = divmod(u, self.w)
        nr, nc = divmod(v, self.w)
        return self.cell * math.hypot(nr - r, nc - c)

    def edge_cost(self, u, v):
        weights = self.cost.ravel()
        return self.length(u, v) * (float(weights[u]) + float(weights[v])) / 2

    def neighbours(self, u):
        row, col = divmod(u, self.w)
        for nr in range(max(0, row - 1), min(self.h, row + 2)):
            for nc in range(max(0, col - 1), min(self.w, col + 2)):
                v = self.node(nr, nc)
                if self.valid(u, v):
                    yield v

    def graphs(self):
        if self._graphs is None:
            allowed = self.allowed
            four_masks = (allowed[:, :-1] & allowed[:, 1:], allowed[:-1, :] & allowed[1:, :])
            corners = allowed[:-1, :-1] & allowed[:-1, 1:] & allowed[1:, :-1] & allowed[1:, 1:]
            starts, ends, lengths = [], [], []
            for mask, origin, shift, factor in (
                (four_masks[0], 0, 1, 1), (four_masks[1], 0, self.w, 1),
                (corners, 0, self.w + 1, math.sqrt(2)), (corners, 1, self.w - 1, math.sqrt(2)),
            ):
                r, c = np.nonzero(mask)
                u = (r * self.w + c + origin).astype(np.int32)
                starts.append(u)
                ends.append(u + shift)
                lengths.append(np.full(u.shape, self.cell * factor, dtype=np.float64))
            u, v, lengths = (np.concatenate(values) for values in (starts, ends, lengths))
            weights = self.cost.ravel().astype(np.float64)
            costs = lengths * (weights[u] + weights[v]) / 2
            rows, cols = np.r_[u, v], np.r_[v, u]
            shape = (self.size, self.size)
            geometric = coo_matrix((np.tile(lengths, 2), (rows, cols)), shape=shape).tocsr()
            weighted = geometric.copy()
            weighted.data = coo_matrix((np.tile(costs, 2), (rows, cols)), shape=shape).tocsr().data
            self._graphs = weighted, geometric
        return self._graphs

    def signature(self):
        key = hashlib.sha256()
        key.update(self.prepared.crs.to_wkt().encode())
        key.update(json.dumps([tuple(self.prepared.affine), self.shape, CONNECTIVITY]).encode())
        key.update(self.blocked.tobytes())
        key.update(self.cost.tobytes())
        key.update(json.dumps([[t[k] for k in ("id", "row", "col", "lon_e_deg", "lat_n_deg")]
                               for t in self.terminals]).encode())
        return key.hexdigest()


@njit(cache=True)
def _astar(indptr, indices, costs, width, start, target, unit, discouraged=None):
    distances = np.full(indptr.size - 1, np.inf)
    predecessors = np.full(indptr.size - 1, -1, dtype=np.int32)
    distances[start] = 0
    tr, tc = divmod(target, width)
    sr, sc = divmod(start, width)
    queue = [(math.hypot(tr - sr, tc - sc) * unit, start, 0.0)]
    while queue:
        _, u, distance = heapq.heappop(queue)
        if distance != distances[u]:
            continue
        if u == target:
            break
        for i in range(indptr[u], indptr[u + 1]):
            v = np.int64(indices[i])
            weight = costs[i]
            if discouraged is not None and (discouraged[u] or discouraged[v]):
                weight *= RESERVE_COST_FACTOR
            candidate = distance + weight
            if candidate < distances[v]:
                distances[v] = candidate
                predecessors[v] = u
                vr, vc = divmod(v, width)
                heapq.heappush(queue, (candidate + unit * math.hypot(tr - vr, tc - vc), v, candidate))
    if not np.isfinite(distances[target]):
        return np.empty(0, dtype=np.int32), np.inf
    count, u = 1, target
    while u != start:
        u = predecessors[u]
        count += 1
    path = np.empty(count, dtype=np.int32)
    u = target
    for i in range(count - 1, -1, -1):
        path[i] = u
        u = predecessors[u]
    return path, distances[target]


def astar(surface, start, target, discouraged=None):
    if not surface.allowed.flat[start] or not surface.allowed.flat[target]:
        return np.empty(0, dtype=np.int32), math.inf
    weighted, _ = surface.graphs()
    return _astar(weighted.indptr, weighted.indices, weighted.data, surface.w,
                  int(start), int(target), surface.cell * surface.min_weight, discouraged)


def reference_paths(surface, cache_dir=None):
    pairs = list(itertools.combinations(range(len(surface.nodes)), 2))
    distances = np.zeros((len(surface.nodes), len(surface.nodes)))
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        path = cache_dir / f"{surface.signature()}.npz"
        if path.exists():
            with np.load(path, allow_pickle=False) as data:
                return {(i, j): data[f"path_{i}_{j}"] for i, j in pairs}, data["distances"]
    routes = {}
    for i, j in pairs:
        routes[i, j], cost = astar(surface, surface.nodes[i], surface.nodes[j])
        distances[i, j] = distances[j, i] = cost
    if cache_dir is not None:
        save_npz(path, distances=distances, **{f"path_{i}_{j}": route for (i, j), route in routes.items()})
    return routes, distances


def save_npz(path, compressed=True, **arrays):
    temp = path.with_name(f".{path.name}.tmp")
    with temp.open("wb") as output:
        writer = np.savez_compressed if compressed else np.savez
        writer(output, **arrays)
    temp.replace(path)


def load_edges(run):
    with np.load(run / "edges.npz", allow_pickle=False) as data:
        return {tuple(pair) for pair in data["edges"].tolist()}


def minimum_forest(nodes, edges):
    """Prim, with fixed tie order, for both terminal closure and expanded edges."""
    adjacency = {u: [] for u in nodes}
    for u, v, weight in edges:
        adjacency[u].append((weight, u, v))
        adjacency[v].append((weight, v, u))
    result, visited = set(), set()
    for start in sorted(adjacency):
        if start in visited:
            continue
        visited.add(start)
        queue = adjacency[start][:]
        heapq.heapify(queue)
        while queue:
            _, u, v = heapq.heappop(queue)
            if v in visited:
                continue
            visited.add(v)
            result.add(edge(u, v))
            for arc in adjacency[v]:
                if arc[2] not in visited:
                    heapq.heappush(queue, arc)
    return result


def prune_leaves(edges, terminals):
    adjacency = defaultdict(set)
    for u, v in edges:
        adjacency[u].add(v)
        adjacency[v].add(u)
    queue = deque(u for u, neighbours in adjacency.items() if len(neighbours) == 1 and u not in terminals)
    while queue:
        u = queue.popleft()
        if len(adjacency[u]) == 1:
            v = adjacency[u].pop()
            adjacency[v].remove(u)
            edges.remove(edge(u, v))
            if len(adjacency[v]) == 1 and v not in terminals:
                queue.append(v)
    return edges


def baseline_edges(method, surface, routes, distances):
    if method == "astar":
        return set().union(*(path_edges(route) for route in routes.values()))
    terminal_mst = minimum_forest(range(len(surface.nodes)),
                                  [(i, j, distances[i, j]) for i, j in routes
                                   if math.isfinite(distances[i, j])])
    expanded = set().union(*(path_edges(routes[pair]) for pair in terminal_mst))
    if method == "mst":
        return expanded
    nodes = {u for pair in expanded for u in pair}
    tree = minimum_forest(nodes, [(u, v, surface.edge_cost(u, v)) for u, v in expanded])
    return prune_leaves(tree, set(surface.nodes))


def adjacency_for(edges):
    adjacency = defaultdict(list)
    for u, v in sorted(edges):
        adjacency[u].append(v)
        adjacency[v].append(u)
    return adjacency


@dataclass
class Network:
    edges: set
    attached: set
    skeleton: np.ndarray = None
    connectors: set = None


@njit(cache=True)
def _thin_in_order(padded, order, protected, removable):
    offsets = (-padded.shape[1]-1, -padded.shape[1], -padded.shape[1]+1,
               -1, 1, padded.shape[1]-1, padded.shape[1], padded.shape[1]+1)
    flat = padded.ravel()
    for u in order:
        if protected[u]:
            continue
        pattern = 0
        for i, offset in enumerate(offsets):
            if flat[u + offset]:
                pattern |= 1 << i
        if removable[pattern]:
            flat[u] = False


@lru_cache(maxsize=1)
def _removable_patterns():
    # A deletion is safe when all remaining neighbours still reach one another
    # through the 3x3 ring by orthogonal steps, including beside a terrain barrier.
    offsets = [i for i in range(9) if i != 4]
    removable = np.zeros(256, dtype=bool)
    for pattern in range(256):
        ring = np.zeros(9, dtype=bool)
        ring[offsets] = [(pattern >> bit) & 1 for bit in range(8)]
        if ring.sum() > 1:
            removable[pattern] = label_components(ring.reshape(3, 3))[1] == 1
    return removable


def anchored_skeleton(mask, nodes):
    """Thin from the boundary inward, preserving endpoints, terminals and 4-connectivity."""
    padded = np.pad(mask, 1)
    distances = distance_transform_edt(padded)
    cells = np.flatnonzero(padded)
    order = cells[np.argsort(distances.flat[cells], kind="stable")]
    protected = np.zeros(padded.shape, dtype=bool)
    rows, cols = np.divmod(nodes, mask.shape[1])
    protected[rows + 1, cols + 1] = True
    _thin_in_order(padded, order, protected.ravel(), _removable_patterns())
    return padded[1:-1, 1:-1]


def trace_mask(surface, trace, logarithmic=False):
    values = trace[surface.allowed]
    if not values.size or values.min() == values.max():
        return np.zeros(surface.shape, dtype=bool)
    threshold = np.expm1(threshold_otsu(np.log1p(values))) if logarithmic else threshold_otsu(values)
    return surface.allowed & (trace > threshold)


def route_buffer(surface, route):
    radius = RESERVE_RADIUS_CELLS
    rows, cols = np.divmod(route, surface.w)
    padded = np.zeros((surface.h + 2 * radius, surface.w + 2 * radius), dtype=bool)
    for dr in range(-radius, radius + 1):
        for dc in range(-radius, radius + 1):
            if dr * dr + dc * dc <= radius * radius:
                padded[rows + radius + dr, cols + radius + dc] = True
    return padded[radius:radius + surface.h, radius:radius + surface.w].ravel()


def pair_road_network(surface, routes, reserves=False):
    """Build primary roads and optionally a spatially separated alternative per pair."""
    roads = set()
    for route in routes.values():
        if not len(route):
            continue
        roads.update(path_edges(route))
        if reserves:
            # Double the search cost within two grid cells of this primary route.
            # Overlap is allowed at bottlenecks. Evaluation always uses the real cost.
            backup, _ = astar(surface, route[0], route[-1], route_buffer(surface, route))
            roads.update(path_edges(backup))
    return Network(roads, {u for u in surface.nodes if surface.allowed.flat[u]})


def trace_corridors(surface, trace):
    """The searchable surface is confined to observed, traversable trail cells."""
    mask = trace_mask(surface, trace, logarithmic=True)
    return Surface(surface.prepared, blocked=~mask, cost=surface.cost)


def terminal_path_core(network):
    """Keep exactly the edges on at least one simple path between distinct terminals."""
    graph = nx.Graph()
    graph.add_edges_from(network.edges)
    blocks = list(nx.biconnected_component_edges(graph))
    # The incidence graph of vertices and biconnected blocks is a forest.
    # Removing its terminal-free leaf branches also removes pendant loops.
    incidence = set()
    for i, block in enumerate(blocks, 1):
        incidence.update((-i, u) for pair in block for u in pair)
    prune_leaves(incidence, network.attached)
    surviving = {-block - 1 for block, _ in incidence}
    edges = {edge(u, v) for i in surviving for u, v in blocks[i]}
    return Network(edges, network.attached, network.skeleton, edges & (network.connectors or set()))


def extract_network(surface, trace, max_connector_m, mode="otsu"):
    if mode in ("trace_routes", "trace_routes_reserve"):
        corridors = trace_corridors(surface, trace)
        routes, _ = reference_paths(corridors)
        return pair_road_network(corridors, routes, reserves=mode == "trace_routes_reserve")
    # Keep the historic extraction modes reproducible. For pair routing a legal
    # diagonal can replace the two sides of a one-cell bend in the skeleton.
    diagonal_routes = mode == "log_otsu_anchored_routes_8"
    route_pairs = diagonal_routes or mode == "log_otsu_anchored_routes"
    skeleton_core = mode == "skeleton_core"
    if route_pairs or skeleton_core:
        mode = "log_otsu_anchored"
    if mode not in ("otsu", "log_otsu", "otsu_anchored", "log_otsu_anchored"):
        raise ValueError(f"Неизвестный режим извлечения сети: {mode}")
    mask = trace_mask(surface, trace, mode.startswith("log_"))
    skeleton = anchored_skeleton(mask, surface.nodes) if mode.endswith("_anchored") else skeletonize(mask)
    tl, tr = skeleton[:-1, :-1], skeleton[:-1, 1:]
    bl, br = skeleton[1:, :-1], skeleton[1:, 1:]
    allowed = surface.allowed
    corners = allowed[:-1, :-1] & allowed[:-1, 1:] & allowed[1:, :-1] & allowed[1:, 1:]
    down_right = tl & br & corners
    down_left = tr & bl & corners
    if not diagonal_routes:
        down_right &= ~tr & ~bl
        down_left &= ~tl & ~br
    masks = (
        (skeleton[:, :-1] & skeleton[:, 1:], 0, 1),
        (skeleton[:-1, :] & skeleton[1:, :], 0, surface.w),
        (down_right, 0, surface.w + 1),
        (down_left, 1, surface.w - 1),
    )
    edges = set()
    for mask, offset, shift in masks:
        row, col = np.nonzero(mask)
        starts = (row * surface.w + col + offset).tolist()
        edges.update((u, u + shift) for u in starts)
    approaches, attached = set(), set()
    for u in surface.nodes:
        if not surface.allowed.flat[u]:
            continue
        queue, distances, parent = [(0.0, u)], {u: 0}, {}
        while queue:
            distance, v = heapq.heappop(queue)
            if distance != distances[v]:
                continue
            if skeleton.flat[v]:
                attached.add(u)
                while v != u:
                    p = parent[v]
                    approaches.add(edge(v, p))
                    v = p
                break
            for nxt in surface.neighbours(v):
                nd = distance + surface.length(v, nxt)
                if nd <= max_connector_m + 1e-9 and nd < distances.get(nxt, math.inf):
                    distances[nxt], parent[nxt] = nd, v
                    heapq.heappush(queue, (nd, nxt))
    approaches -= edges
    adjacency = adjacency_for(edges | approaches)
    keep = set(attached)
    queue = deque(sorted(attached))
    while queue:
        for v in adjacency.get(queue.popleft(), ()):
            if v not in keep:
                keep.add(v)
                queue.append(v)
    network = Network({e for e in edges | approaches if e[0] in keep}, attached,
                      skeleton, {e for e in approaches if e[0] in keep})
    if skeleton_core:
        return terminal_path_core(network)
    return trip_roads(surface, network) if route_pairs else network


def graph_distances(adjacency, costs, origin):
    queue, distances, parent = [(0.0, origin)], {origin: 0.0}, {}
    while queue:
        distance, u = heapq.heappop(queue)
        if distance != distances[u]:
            continue
        for v in adjacency.get(u, ()):
            nd = distance + costs[edge(u, v)]
            if nd < distances.get(v, math.inf):
                distances[v], parent[v] = nd, u
                heapq.heappush(queue, (nd, v))
    return distances, parent


def trip_roads(surface, network):
    """Union of minimum-cost routes for the reachable terminal pairs on these roads."""
    adj = adjacency_for(network.edges)
    costs = {e: surface.edge_cost(*e) for e in network.edges}
    used = set()
    for i, u in enumerate(surface.nodes):
        if u not in network.attached:
            continue
        distances, parent = graph_distances(adj, costs, u)
        for v in surface.nodes[i + 1:]:
            if v in network.attached and v in distances:
                while v != u:
                    used.add(edge(v, parent[v]))
                    v = parent[v]
    return Network(used, network.attached, network.skeleton, used & (network.connectors or set()))


def terminals_linked(network, terminals):
    if not set(terminals) <= network.attached:
        return False
    adjacency = adjacency_for(network.edges)
    reached, queue = {terminals[0]}, deque([terminals[0]])
    while queue:
        for v in adjacency.get(queue.popleft(), ()):
            if v not in reached:
                reached.add(v)
                queue.append(v)
    return set(terminals) <= reached


def critical_bridges(adjacency, terminals, root):
    """Find bridges with at least one terminal on each side using iterative DFS."""
    entry, low = {root: 0}, {root: 0}
    count = {root: int(root in terminals)}
    stack = [(root, None, iter(adjacency.get(root, ())))]
    bridges = set()
    while stack:
        u, parent, children = stack[-1]
        v = next(children, None)
        if v is None:
            stack.pop()
            if parent is not None:
                low[parent] = min(low[parent], low[u])
                count[parent] += count[u]
                if low[u] > entry[parent] and 0 < count[u] < len(terminals):
                    bridges.add(edge(u, parent))
        elif v != parent:
            if v in entry:
                low[u] = min(low[u], entry[v])
            else:
                entry[v] = low[v] = len(entry)
                count[v] = int(v in terminals)
                stack.append((v, u, iter(adjacency[v])))
    return bridges


def tour_cost(matrix):
    return min(sum(matrix[u, v] for u, v in zip((0, *order), (*order, 0)))
               for order in itertools.permutations(range(1, len(matrix))))


def traction_work_per_kg(length, dz, gravity, rolling):
    # cos(theta)*hypot(length, dz) = length; sin(theta)*hypot(length, dz) = dz.
    return gravity * (rolling * length + max(dz, 0))


def evaluate(surface, network, reference, rover):
    adjacency = adjacency_for(network.edges)
    if any(not surface.valid(*e) for e in network.edges):
        raise ValueError("Итоговая сеть содержит запрещённый переход")
    lengths = {e: surface.length(*e) for e in sorted(network.edges)}
    costs = {e: surface.edge_cost(*e) for e in lengths}
    total = sum(lengths.values())
    slopes = surface.prepared.arrays["slope_deg"].ravel()
    elevations = surface.prepared.arrays["dem_m"].ravel()
    edge_slopes = {e: max(slopes[e[0]], slopes[e[1]]) for e in lengths}
    nodes = surface.nodes
    distances = np.full(reference.shape, np.inf)
    np.fill_diagonal(distances, 0)
    parents = {}
    for i, u in enumerate(nodes):
        if u in network.attached:
            reachable, parent = graph_distances(adjacency, costs, u)
            parents[u] = parent
            for j, v in enumerate(nodes):
                if v in network.attached:
                    distances[i, j] = reachable.get(v, math.inf)
    pairs = np.triu_indices(len(nodes), 1)
    finite = np.isfinite(distances[pairs])
    connected = bool(finite.all())
    ratios = np.zeros(len(finite))
    ratios[finite] = reference[pairs][finite] / distances[pairs][finite]
    ft = 0.0
    if total and connected:
        critical = critical_bridges(adjacency, set(nodes), nodes[0])
        ft = sum(length for e, length in lengths.items() if e not in critical) / total
    full_tour, ref_tour = tour_cost(distances), tour_cost(reference)
    metrics = {
        "TL_km": total / 1000, "C": sum(costs.values()), "Q": float(finite.mean()),
        "E": float(ratios.mean()), "FT": ft, "connected": connected,
        "max_slope_deg": float(max(edge_slopes.values(), default=math.nan)),
        "share_TL_slope_gt_15": sum(l for e, l in lengths.items() if edge_slopes[e] > 15) / total if total else 0,
        "share_TL_slope_gt_20": sum(l for e, l in lengths.items() if edge_slopes[e] > 20) / total if total else 0,
        "tour_C": full_tour, "surface_tour_C": ref_tour,
        "tour_ratio": full_tour / ref_tour if math.isfinite(ref_tour) else math.inf,
        "connector_share_TL": sum(lengths[e] for e in sorted(network.connectors or ())) / total if total else 0,
        "edge_count": len(lengths), "unattached": ",".join(t["id"] for t, u in zip(surface.terminals, nodes)
                                                         if u not in network.attached),
        "outside_base_component": ",".join(t["id"] for t, u, d in
                                            zip(surface.terminals, nodes, distances[0])
                                            if u in network.attached and not math.isfinite(d)),
    }
    trips, base = [], nodes[0]
    for i, t in enumerate(surface.terminals[1:], 1):
        distance = float(distances[0, i])
        reached = math.isfinite(distance)
        specific = math.inf
        if reached:
            specific, v = 0.0, nodes[i]
            while v != base:
                u = parents[base][v]
                length, dz = lengths[edge(u, v)], float(elevations[v]) - float(elevations[u])
                specific += traction_work_per_kg(length, dz, rover["gravity"], rover["rolling"])
                specific += traction_work_per_kg(length, -dz, rover["gravity"], rover["rolling"])
                v = u
        trips.append({"target": t["id"], "weight": t["weight"], "reached": reached,
                      "path_C": distance, "work_J_per_kg": specific,
                      "energy_kWh": specific * rover["mass_kg"] / 3_600_000})
    total_weight = sum(t["weight"] for t in trips)
    for name in ("path_C", "work_J_per_kg", "energy_kWh"):
        metrics[f"weighted_{name}"] = sum(t["weight"] * t[name] for t in trips) / total_weight
    return metrics, trips


@njit(cache=True)
def _ray(allowed, row, col, vr, vc, length):
    """Traverse all cells intersected by the segment, checking the corner rule."""
    h, w = allowed.shape
    r, c = int(math.floor(row)), int(math.floor(col))
    if not (0 <= r < h and 0 <= c < w) or not allowed[r, c]:
        return -1, -1
    target_r = int(math.floor(row + vr * length))
    target_c = int(math.floor(col + vc * length))
    if not (0 <= target_r < h and 0 <= target_c < w):
        return -1, -1
    dr = 1 if vr > 0 else -1
    dc = 1 if vc > 0 else -1
    ir = 1 / abs(vr) if vr != 0 else math.inf
    ic = 1 / abs(vc) if vc != 0 else math.inf
    nr = ((r + 1 - row) if dr > 0 else (row - r)) * ir if vr != 0 else math.inf
    nc = ((c + 1 - col) if dc > 0 else (col - c)) * ic if vc != 0 else math.inf
    while r != target_r or c != target_c:
        if r != target_r and c != target_c and abs(nr - nc) <= 1e-12:
            if not (allowed[r + dr, c] and allowed[r, c + dc]):
                return -1, -1
            r += dr
            c += dc
            nr += ir
            nc += ic
        elif c == target_c or (r != target_r and nr < nc):
            r += dr
            nr += ir
        else:
            c += dc
            nc += ic
        if not allowed[r, c]:
            return -1, -1
    return r, c


@njit(cache=True)
def _diffuse(trace, out, allowed, diffusion, retention):
    h, w = trace.shape
    for r in range(h):
        for c in range(w):
            if not allowed[r, c]:
                out[r, c] = 0
                continue
            middle = trace[r, c]
            flux = 0.0
            if r > 0 and allowed[r - 1, c]:
                flux += trace[r - 1, c] - middle
            if r + 1 < h and allowed[r + 1, c]:
                flux += trace[r + 1, c] - middle
            if c > 0 and allowed[r, c - 1]:
                flux += trace[r, c - 1] - middle
            if c + 1 < w and allowed[r, c + 1]:
                flux += trace[r, c + 1] - middle
            out[r, c] = (middle + diffusion * flux) * retention


@njit(cache=True)
def _move(agents, allowed, trace, attraction, sensor_angle, sensor_distance,
          move_length, noise, random, deposit, additions):
    additions.fill(0)
    angles = (-sensor_angle, 0.0, sensor_angle)
    choices = np.empty(3, dtype=np.float64)
    for i in range(agents.shape[0]):
        row, col, heading = agents[i]
        best, count = -math.inf, 0
        for offset in angles:
            direction = heading + offset
            r, c = _ray(allowed, row, col, math.sin(direction), math.cos(direction), sensor_distance)
            if r < 0:
                continue
            score = math.log1p(trace[r, c]) + attraction[r, c]
            if score > best:
                best, count = score, 0
            if score == best:
                choices[count] = direction
                count += 1
        if count:
            direction = choices[int(random[i, 0] * count)] + noise * (2 * random[i, 1] - 1)
            vr, vc = math.sin(direction), math.cos(direction)
            r, c = _ray(allowed, row, col, vr, vc, move_length)
            if r >= 0:
                agents[i, 0] = row + vr * move_length
                agents[i, 1] = col + vc * move_length
                agents[i, 2] = direction % (2 * math.pi)
                additions[r, c] += deposit
                continue
        agents[i, 2] = random[i, 2] * (2 * math.pi)


def station_hull_distance(surface, allowed):
    stations = np.zeros(surface.shape, dtype=bool)
    stations.flat[surface.nodes] = True
    hull = convex_hull_image(stations & allowed)
    return distance_transform_edt(~hull) * surface.cell


class SlimeMoldSimulation:
    def __init__(self, surface, settings, rng, decay_rate, initial=None, closure=False, food_cache=None):
        self.surface, self.settings, self.rng = surface, settings, rng
        self.decay_rate = decay_rate
        self.step_count = self.relocated = self.stable = 0
        self.phase_offset = 0
        self.previous_edges = None
        self.trace = np.zeros(surface.shape, dtype=np.float32)
        self._diffused, self._additions = np.zeros_like(self.trace), np.zeros_like(self.trace)
        components, _ = label_components(surface.allowed)
        base = components.flat[surface.nodes[0]]
        self.component = (components == base) if base else np.zeros(surface.shape, dtype=bool)
        self.agents = np.empty((0, 3), dtype=float)
        self._rebuild_food_map(food_cache)
        self.attraction = (settings["food_gain"] * self.food_map - (surface.cost - 1)).astype(np.float32)
        self.hull_distance_m = None
        margin = settings.get("spawn_hull_margin_m")
        falloff = settings.get("territory_falloff_m")
        if margin is not None:
            if not np.isfinite(margin) or margin < 0:
                raise ValueError("spawn_hull_margin_m должен быть конечным и неотрицательным")
            if self.component.any():
                self.hull_distance_m = station_hull_distance(surface, self.component)
        if falloff is not None:
            if margin is None or not np.isfinite(falloff) or falloff <= 0:
                raise ValueError("territory_falloff_m требует положительного масштаба и заданного стартового поля")
            if self.hull_distance_m is not None:
                self.attraction -= np.maximum(self.hull_distance_m - margin, 0) / falloff
        if initial is not None:
            self.restore(initial, closure)
        elif self.component.any():
            self._initialize_agents()

    def _rebuild_food_map(self, cache):
        if cache is not None:
            key = (self.surface.signature(), self.settings["food_range_m"],
                   tuple(t["weight"] for t in self.surface.terminals))
            if key in cache:
                self.food_map = cache[key]
                return
        self.food_map = np.zeros_like(self.trace)
        if self.component.any():
            _, geometric = self.surface.graphs()
            for node, terminal in zip(self.surface.nodes, self.surface.terminals):
                if not self.surface.allowed.flat[node]:
                    continue
                distance = dijkstra(geometric, indices=node).reshape(self.surface.shape)
                field = terminal["weight"] * np.exp(-distance / self.settings["food_range_m"])
                np.maximum(self.food_map, field, out=self.food_map)
        if cache is not None:
            cache[key] = self.food_map

    def _initialize_agents(self):
        count = self.settings["agents"]
        uniform = count // 2
        h, w = self.surface.shape
        candidates = np.flatnonzero(self.component)
        if self.hull_distance_m is None:
            scout_pool = candidates
        else:
            scout_pool = np.flatnonzero(self.component & (self.hull_distance_m <= self.settings["spawn_hull_margin_m"]))
        chunks = [self.rng.choice(scout_pool, uniform)]
        radius = self.settings["spawn_radius_cells"]
        share, extra = divmod(count - uniform, len(self.surface.nodes))
        for i, node in enumerate(self.surface.nodes):
            r, c = divmod(node, w)
            rows = np.arange(max(0, r - radius), min(h, r + radius + 1))
            cols = np.arange(max(0, c - radius), min(w, c + radius + 1))
            rr, cc = np.meshgrid(rows, cols, indexing="ij")
            inside = ((rr - r)**2 + (cc - c)**2 <= radius**2) & self.component[rr, cc]
            pool = (rr[inside] * w + cc[inside]) if inside.any() else candidates
            chunks.append(self.rng.choice(pool, share + (i < extra)))
        row, col = np.divmod(np.concatenate(chunks), w)
        self.agents = np.column_stack((row + 0.5, col + 0.5, self.rng.uniform(0, 2 * np.pi, count)))

    @property
    def exploring(self):
        return self.phase_offset + self.step_count < self.settings["exploration_steps"]

    def step(self):
        s = self.settings
        noise = s["exploration_noise_rad"] if self.exploring else s["pruning_noise_rad"]
        deposit = s["exploration_deposit"] if self.exploring else s["pruning_deposit"]
        _diffuse(self.trace, self._diffused, self.surface.allowed, s["diffusion"], 1 - self.decay_rate)
        _move(self.agents, self.surface.allowed, self._diffused, self.attraction,
              math.radians(s["sensor_angle_deg"]), s["sensor_distance_cells"], s["step_cells"],
              noise, self.rng.random((len(self.agents), 3)), deposit, self._additions)
        np.add(self._diffused, self._additions, out=self.trace)
        self.step_count += 1

    def checkpoint(self, path, times):
        previous = np.asarray(sorted(self.previous_edges or ()), dtype=np.int32).reshape(-1, 2)
        save_npz(path, compressed=False, trace=self.trace, food=self.food_map, agents=self.agents, previous=previous,
                 metadata=json.dumps({"step": self.step_count, "phase_offset": self.phase_offset,
                                      "phase": "exploration" if self.exploring else "pruning",
                                      "relocated": self.relocated, "stable": self.stable,
                                      "had_previous": self.previous_edges is not None,
                                      "rng": self.rng.bit_generator.state, "times": times}))

    def restore(self, path, closure):
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(data["metadata"].item())
            self.trace[:] = data["trace"]
            self.agents = data["agents"]
            self.rng.bit_generator.state = meta["rng"]
            if not closure:
                self.step_count = meta["step"]
                self.phase_offset = meta["phase_offset"]
                self.relocated, self.stable = meta["relocated"], meta["stable"]
                if meta["had_previous"]:
                    self.previous_edges = {tuple(pair) for pair in data["previous"]}
                return
        self.phase_offset = meta["phase_offset"] + meta["step"]
        self.trace[~self.surface.allowed] = 0
        rows, cols = self.agents[:, :2].astype(int).T
        moved = ~self.surface.allowed[rows, cols]
        self.relocated = int(moved.sum())
        if self.relocated:
            nearest = distance_transform_edt(~self.surface.allowed, return_distances=False, return_indices=True)
            self.agents[moved, :2] = nearest[:, rows[moved], cols[moved]].T + 0.5

    def extract(self):
        return extract_network(self.surface, self.trace, self.settings["connector_m"],
                               self.settings.get("extraction", "otsu"))


def jaccard(left, right):
    union = left | right
    return len(left & right) / len(union) if union else math.nan


def simulate(model, checkpoint, frame=None, growth=None):
    s = model.settings
    times = {"build_s": 0.0, "extract_s": 0.0}
    if checkpoint.exists():
        with np.load(checkpoint, allow_pickle=False) as data:
            times.update(json.loads(data["metadata"].item())["times"])
    for _ in range(model.step_count, s["max_steps"]):
        if model.stable >= s["stable_comparisons"]:
            break
        start = perf_counter()
        model.step()
        times["build_s"] += perf_counter() - start
        step = model.step_count
        check = step % s["check_every"] == 0
        if check:
            start = perf_counter()
            if model.phase_offset + step > s["exploration_steps"]:
                candidate = model.extract()
                previous = model.previous_edges
                stable = (previous is not None and jaccard(previous, candidate.edges) >= s["jaccard"]
                          and terminals_linked(candidate, model.surface.nodes))
                model.stable = model.stable + 1 if stable else 0
                model.previous_edges = candidate.edges
            times["extract_s"] += perf_counter() - start
        if growth is not None and step in growth:
            save_npz(checkpoint.parent / f"growth_{step:04}.npz", trace=model.trace, step=step)
        if check or step == s["max_steps"]:
            model.checkpoint(checkpoint, times)
        if frame is not None and (step % s["video_every"] == 0 or step == s["max_steps"]):
            frame(model.trace, step)
    start = perf_counter()
    network = model.extract()
    times["extract_s"] += perf_counter() - start
    if growth is not None and model.step_count not in growth:
        save_npz(checkpoint.parent / f"growth_{model.step_count:04}.npz", trace=model.trace, step=model.step_count)
    model.checkpoint(checkpoint, times)
    status = "converged" if model.stable >= s["stable_comparisons"] else "step_limit"
    return network, status, times
