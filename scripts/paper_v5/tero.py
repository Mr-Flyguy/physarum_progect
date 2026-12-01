"""Tero et al. (2010) adaptive flow network model on a coarse walkable grid of the Aristarchus plateau."""

from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import spsolve

from lunar.network import edge


def build_tero_coarse_graph(surface, stride: int = 12, max_nodes: int = 15000) -> dict:
    """Build 8-neighbor walkable coarse graph, validate full fine-grid segments, and keep main component."""
    rs = np.arange(0, surface.h, int(stride), dtype=np.int32)
    cs = np.arange(0, surface.w, int(stride), dtype=np.int32)
    mask = surface.allowed[np.ix_(rs, cs)]
    pts = np.argwhere(mask)
    idx_map = np.full(mask.shape, -1, dtype=np.int32)
    idx_map[mask] = np.arange(len(pts), dtype=np.int32)

    u_list: list[int] = []
    v_list: list[int] = []
    l_list_km: list[float] = []
    geom_l_list_km: list[float] = []
    fine_segs: list[list[tuple[int, int]]] = []
    cost = surface.cost

    for i, (r_i, c_i) in enumerate(pts):
        fr, fc = int(rs[r_i]), int(cs[c_i])
        for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
            nr_i, nc_i = int(r_i) + dr, int(c_i) + dc
            if not (0 <= nr_i < len(rs) and 0 <= nc_i < len(cs)):
                continue
            j = int(idx_map[nr_i, nc_i])
            if j < 0:
                continue
            ok = True
            cost_sum = 0.0
            seg: list[tuple[int, int]] = []
            for step in range(int(stride)):
                cr1, cc1 = fr + dr * step, fc + dc * step
                cr2, cc2 = cr1 + dr, cc1 + dc
                c1 = cr1 * surface.w + cc1
                c2 = cr2 * surface.w + cc2
                if not surface.valid(c1, c2):
                    ok = False
                    break
                cost_sum += 0.5 * (float(cost[cr1, cc1]) + float(cost[cr2, cc2]))
                seg.append(edge(c1, c2))
            if ok:
                u_list.append(i)
                v_list.append(j)
                mean_cost = cost_sum / float(stride)
                seg_len_km = (float(surface.cell) / 1000.0) * float(stride) * float(np.hypot(dr, dc))
                geom_l_list_km.append(seg_len_km)
                l_list_km.append(seg_len_km * mean_cost)
                fine_segs.append(seg)

    u0 = np.asarray(u_list, dtype=np.int32)
    v0 = np.asarray(v_list, dtype=np.int32)
    l0 = np.asarray(l_list_km, dtype=np.float64)
    gl0 = np.asarray(geom_l_list_km, dtype=np.float64)
    g0 = coo_matrix((np.ones(len(u0) * 2), (np.r_[u0, v0], np.r_[v0, u0])), shape=(len(pts), len(pts))).tocsr()
    _, labels = connected_components(g0, directed=False)
    main_comp = int(np.argmax(np.bincount(labels)))
    keep_nodes = np.flatnonzero(labels == main_comp)
    if keep_nodes.size > max_nodes:
        raise ValueError(f"Coarse Tero graph has {keep_nodes.size} nodes > max_nodes={max_nodes}; increase stride")

    remap = np.full(len(pts), -1, dtype=np.int32)
    remap[keep_nodes] = np.arange(keep_nodes.size, dtype=np.int32)
    edge_keep = (remap[u0] >= 0) & (remap[v0] >= 0)
    u_arr = remap[u0[edge_keep]]
    v_arr = remap[v0[edge_keep]]
    l_arr = l0[edge_keep]
    gl_arr = gl0[edge_keep]
    kept_fine = [fine_segs[k] for k in np.flatnonzero(edge_keep)]

    node_rc = np.column_stack([rs[pts[keep_nodes, 0]], cs[pts[keep_nodes, 1]]]).astype(np.int32)
    st_nodes = []
    for term in surface.terminals:
        tr, tc = int(term["row"]), int(term["col"])
        d2 = (node_rc[:, 0] - tr) ** 2 + (node_rc[:, 1] - tc) ** 2
        st_nodes.append(int(np.argmin(d2)))

    return build_tero_solver_cache({
        "stride": int(stride),
        "n_nodes": int(keep_nodes.size),
        "n_edges": int(u_arr.size),
        "node_rc": node_rc,
        "station_nodes": np.asarray(st_nodes, dtype=np.int32),
        "u": u_arr,
        "v": v_arr,
        "L": l_arr,
        "geom_L_km": gl_arr,
        "fine_segments": kept_fine,
    })


def build_tero_solver_cache(graph: dict) -> dict:
    """Precompute static reduced CSC Laplacian template and direct slot offsets for zero-alloc updates."""
    n = int(graph["n_nodes"])
    st_nodes = [int(x) for x in graph["station_nodes"]]
    if len(set(st_nodes)) < 2:
        raise ValueError("Tero graph requires at least 2 distinct terminal nodes")
    ref_sink = st_nodes[0]
    free = np.ones(n, dtype=bool)
    free[ref_sink] = False
    fmap = np.full(n, -1, dtype=np.int32)
    fmap[free] = np.arange(n - 1, dtype=np.int32)

    u_arr = np.asarray(graph["u"], dtype=np.int32)
    v_arr = np.asarray(graph["v"], dtype=np.int32)
    uu = fmap[u_arr]
    vv = fmap[v_arr]
    kp = (uu >= 0) & (vv >= 0)
    idx_k = np.flatnonzero(kp)

    ru = np.r_[uu[kp], vv[kp], np.arange(n - 1, dtype=np.int32)]
    rv = np.r_[vv[kp], uu[kp], np.arange(n - 1, dtype=np.int32)]
    tpl = coo_matrix((np.ones(len(ru), dtype=np.float64), (ru, rv)), shape=(n - 1, n - 1)).tocsc()
    tpl.sort_indices()
    indptr = tpl.indptr
    indices = tpl.indices

    pos_u = np.empty(idx_k.size, dtype=np.int32)
    pos_v = np.empty(idx_k.size, dtype=np.int32)
    for pos, e_i in enumerate(idx_k):
        a = int(uu[e_i])
        b = int(vv[e_i])
        pos_u[pos] = indptr[b] + int(np.searchsorted(indices[indptr[b] : indptr[b + 1]], a))
        pos_v[pos] = indptr[a] + int(np.searchsorted(indices[indptr[a] : indptr[a + 1]], b))
    pos_diag = np.array(
        [indptr[j] + int(np.searchsorted(indices[indptr[j] : indptr[j + 1]], j)) for j in range(n - 1)],
        dtype=np.int32,
    )
    out = {
        **graph,
        "ref_sink": ref_sink,
        "free_mask": free,
        "csc_template": tpl,
        "kp_mask": kp,
        "pos_u": pos_u,
        "pos_v": pos_v,
        "pos_diag": pos_diag,
    }
    if "geom_L_km" not in out:
        out["geom_L_km"] = np.asarray(out["L"], dtype=np.float64)
    return out


def run_tero_dynamics(
    graph: dict,
    mu: float,
    I0: float,
    seed: int,
    steps: int = 3000,
    dt: float = 0.05,
    tol: float = 1e-5,
) -> tuple[np.ndarray, int, bool, np.ndarray]:
    """Run Tero (2010) conductance ODE returning (D_bar_last_third, steps_executed, converged, last_flux)."""
    n = int(graph["n_nodes"])
    m = int(graph["n_edges"])
    u_arr = graph["u"]
    v_arr = graph["v"]
    L_arr = graph["L"]
    st_nodes = graph["station_nodes"]
    free = graph["free_mask"]
    kp = graph["kp_mask"]
    pos_u = graph["pos_u"]
    pos_v = graph["pos_v"]
    pos_diag = graph["pos_diag"]
    A = graph["csc_template"].copy()

    n_st = len(st_nodes)
    rng = np.random.default_rng(int(seed))
    D = np.maximum(1.0 + 0.01 * rng.standard_normal(m), 1e-4)

    rhs = np.zeros(n, dtype=np.float64)
    p_full = np.zeros(n, dtype=np.float64)
    Q = np.zeros(m, dtype=np.float64)
    converged = False
    steps_run = 0
    sink_val = -float(I0) / float(n_st - 1)
    avg_start_idx = (2 * int(steps)) // 3
    D_sum = np.zeros(m, dtype=np.float64)
    avg_count = 0

    for step_idx in range(int(steps)):
        src = int(st_nodes[int(rng.integers(0, n_st))])
        cond = D / L_arr
        deg = np.bincount(u_arr, weights=cond, minlength=n) + np.bincount(v_arr, weights=cond, minlength=n)
        A.data[pos_u] = -cond[kp]
        A.data[pos_v] = -cond[kp]
        A.data[pos_diag] = deg[free]

        rhs.fill(0.0)
        rhs[st_nodes] = sink_val
        rhs[src] = float(I0)
        x = spsolve(A, rhs[free])
        p_full.fill(0.0)
        p_full[free] = x
        Q = cond * (p_full[u_arr] - p_full[v_arr])
        aQ = np.abs(Q) ** float(mu)
        dD = float(dt) * ((aQ / (1.0 + aQ)) - D)
        D = np.maximum(D + dD, 1e-12)
        steps_run = step_idx + 1
        if step_idx >= avg_start_idx:
            D_sum += D
            avg_count += 1
        if float(np.max(np.abs(dD))) < float(tol):
            converged = True
            break

    D_bar = (D_sum / float(avg_count)) if avg_count > 0 else D.copy()
    return D_bar, steps_run, converged, Q


def active_tero_edge_mask(D_bar: np.ndarray, alpha: float) -> np.ndarray:
    """Return boolean mask of coarse edges satisfying D_bar >= alpha * max(D_bar)."""
    arr = np.asarray(D_bar, dtype=np.float64)
    if arr.size == 0:
        return np.zeros(0, dtype=bool)
    d_max = float(np.max(arr))
    if d_max <= 0.0:
        return np.zeros(arr.shape, dtype=bool)
    return arr >= float(alpha) * d_max


def analyze_tero_guide_subgraph(graph: dict, D_bar: np.ndarray, alpha: float) -> dict:
    """Compute E, V, C, Betti-1 cycles (E - V + C), geometric length (km), and all-station connectivity."""
    mask = active_tero_edge_mask(D_bar, alpha)
    idx = np.flatnonzero(mask)
    e_cnt = int(idx.size)
    if e_cnt == 0:
        return {
            "active_edges": 0,
            "active_vertices": 0,
            "components": 0,
            "cycles": 0,
            "guide_length_km": 0.0,
            "stations_connected": False,
        }

    u_arr = graph["u"]
    v_arr = graph["v"]
    geom_l = np.asarray(graph.get("geom_L_km", graph["L"]), dtype=np.float64)
    guide_len_km = float(np.sum(geom_l[idx]))

    n = int(graph["n_nodes"])
    parent = list(range(n))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    act_u = u_arr[idx].tolist()
    act_v = v_arr[idx].tolist()
    for a, b in zip(act_u, act_v):
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[rb] = ra

    active_nodes = set(act_u) | set(act_v)
    v_cnt = len(active_nodes)
    c_cnt = len({_find(x) for x in active_nodes})
    cycles = e_cnt - v_cnt + c_cnt

    st_nodes = [int(x) for x in graph["station_nodes"]]
    stations_conn = (
        len(st_nodes) > 0
        and all(s in active_nodes for s in st_nodes)
        and len({_find(s) for s in st_nodes}) == 1
    )
    return {
        "active_edges": e_cnt,
        "active_vertices": v_cnt,
        "components": c_cnt,
        "cycles": int(cycles),
        "guide_length_km": guide_len_km,
        "stations_connected": bool(stations_conn),
    }


def extract_tero_guide_edges(graph: dict, D_bar: np.ndarray, alpha: float) -> set[tuple[int, int]]:
    """Rasterize coarse Tero edges satisfying D_bar >= alpha * max(D_bar) into fine-grid sorted edge tuples."""
    fine_segs = graph["fine_segments"]
    mask = active_tero_edge_mask(D_bar, alpha)
    guide: set[tuple[int, int]] = set()
    for idx in np.flatnonzero(mask).tolist():
        guide.update(fine_segs[idx])
    return guide
