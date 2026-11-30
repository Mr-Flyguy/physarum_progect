"""Paired geographic outages and matched-length road designs on the Aristarchus map."""

from collections import defaultdict
from itertools import combinations
import math

import numpy as np
from scipy.spatial import cKDTree

from .budget import (BUDGET_TOLERANCE, GUIDE_MODE, GUIDE_PENALTY, GUIDE_RANGE_M, RING_SEPARATION_M,
                           SCOUT_MARGIN_M, TERRITORY_FALLOFF_M, budget_networks, ring_separation_metrics)
from .network import (Network, SlimeMoldSimulation, adjacency_for, baseline_edges, edge, evaluate,
                           extract_network, graph_distances, path_edges, reference_paths, save_npz,
                           station_hull_distance)
from .resilience import Observation, RoadGraph, summarize
from .surface import make_mask, write_csv, write_json


STEPS = 350
COUNTS = (1, 2, 3)
ZONE_HALF_CELLS = 10
DEFAULT_BUDGETS_KM = [500, 550]
DEFAULT_SEPARATIONS_M = [2400, 4000, 6000, 8000]
CENTRE_MARGIN_M = 5000
REMOTE_M = 20000
BOOTSTRAP_SEED = 761027
BOOTSTRAP_DRAWS = 5000
# Local projected metres. This location is fixed independently of the validation designs.
FIXED_XY = (28440, -23760)
SITE_HALF_SIDE_M = 95


def budget_options(config, budgets=None, guide_mode=None, ring_separation_m=None):
    raw = dict(config.settings.get("budget") or {})
    side = int(raw.get("square_side_cells", 2 * ZONE_HALF_CELLS + 1))
    if side < 1 or side % 2 == 0:
        raise ValueError("budget.square_side_cells должно быть нечётным положительным целым")
    opts = dict(
        budgets_km=list(budgets if budgets is not None else raw.get("budgets_km", DEFAULT_BUDGETS_KM)),
        tolerance_fraction_below=float(raw.get("tolerance_fraction_below", BUDGET_TOLERANCE)),
        guide_penalty=float(raw.get("guide_penalty", GUIDE_PENALTY)),
        guide_range_m=float(raw.get("guide_range_m", GUIDE_RANGE_M)),
        ring_separation_m=float(ring_separation_m if ring_separation_m is not None
                                else raw.get("ring_separation_m", RING_SEPARATION_M)),
        guide_mode=str(guide_mode if guide_mode is not None else raw.get("guide_mode", GUIDE_MODE)),
        sensitivity_separations_m=[float(v) for v in raw.get("sensitivity_separations_m", DEFAULT_SEPARATIONS_M)],
        square_side_cells=side,
        zone_half_cells=(side - 1) // 2,
    )
    if not opts["budgets_km"] or len(set(opts["budgets_km"])) != len(opts["budgets_km"]) or not all(
            np.isfinite(b) and b > 0 for b in opts["budgets_km"]):
        raise ValueError("Укажите разные положительные конечные бюджеты в километрах")
    if not (0 < opts["tolerance_fraction_below"] < 1):
        raise ValueError("budget.tolerance_fraction_below должен быть в (0, 1)")
    if opts["guide_penalty"] < 0 or opts["guide_range_m"] <= 0 or opts["ring_separation_m"] < 0:
        raise ValueError("Недопустимые параметры штрафа или разнесения кольца в budget:")
    if opts["guide_mode"] not in ("static", "exclusive"):
        raise ValueError(f"Неизвестный режим ориентира: {opts['guide_mode']}")
    return opts


def common_footprints(surface, hull_m, trials, seed):
    pool = np.flatnonzero(surface.allowed & (hull_m <= CENTRE_MARGIN_M))
    rng = np.random.default_rng(seed)
    centres = np.array([rng.choice(pool, size=max(COUNTS), replace=False) for _ in range(trials)])
    x, y = FIXED_XY
    corners = [(x-95, y-95), (x+95, y-95), (x+95, y+95), (x-95, y+95), (x-95, y-95)]
    fixed = np.flatnonzero(make_mask([{"type":"Polygon", "coordinates":[corners]}],
                                     surface.shape, surface.prepared.affine))
    return centres, fixed


def geographic_scenarios(roads, width, centres, fixed, zone_half_cells=ZONE_HALF_CELLS):
    cells = np.array(sorted(roads.cell_roads), dtype=np.int64)
    unique, inverse = np.unique(centres.ravel(), return_inverse=True)
    locations = np.column_stack(np.divmod(unique, width))
    nearby = cKDTree(np.column_stack(np.divmod(cells, width))).query_ball_point(
        locations, zone_half_cells, p=np.inf)
    impacted = [set().union(*(roads.cell_roads[cells[j]] for j in ids)) for ids in nearby]
    trials = inverse.reshape(centres.shape)
    cache = {}
    for k in COUNTS:
        matrices, losses, km, hit = [], [], [], 0
        for sequence in trials:
            failed = tuple(sorted(set().union(*(impacted[i] for i in sequence[:k]))))
            if failed not in cache:
                cache[failed] = roads.distances(failed)
            matrices.append(cache[failed])
            losses.append(len(failed))
            km.append(roads.lengths[list(failed)].sum())
            hit += bool(failed)
        yield "shared_squares", k, np.stack(matrices), np.mean(losses), np.mean(km), hit
    failed = sorted(set().union(*(roads.cell_roads.get(c, ()) for c in fixed)))
    yield "shared_site_legacy", 1, roads.distances(failed)[None, :], len(failed), roads.lengths[failed].sum(), int(bool(failed))


def _cell_center_xy(surface, node):
    row, col = divmod(int(node), surface.w)
    return surface.prepared.affine * (col + 0.5, row + 0.5)


def _geometric_midpoint(surface, edges, origin, destination):
    lengths = {e: surface.length(*e) / 1000 for e in edges}
    distances, parents = graph_distances(adjacency_for(edges), lengths, origin)
    if destination not in distances or distances[destination] <= 0:
        return None, math.inf, None
    nodes = [destination]
    while nodes[-1] != origin:
        nodes.append(parents[nodes[-1]])
    before = nodes[::-1]
    d0 = distances[destination]
    changes = list(zip(before, before[1:]))
    cumulative = np.cumsum([lengths[edge(*e)] for e in changes])
    midpoint = edge(*changes[int(cumulative.searchsorted(d0 / 2))])
    return before, d0, midpoint


def own_path_site_scenario(surface, net, roads, origin, destination, half_side_m=SITE_HALF_SIDE_M):
    """Close a 190x190 m square at the midpoint of the network's own shortest origin->destination path."""
    _, _, midpoint = _geometric_midpoint(surface, net.edges, origin, destination)
    if midpoint is None:
        return "own_path_site", 1, roads.distances()[None, :], 0, 0.0, 0
    x, y = np.mean([_cell_center_xy(surface, u) for u in midpoint], axis=0)
    corners = [(x - half_side_m, y - half_side_m), (x + half_side_m, y - half_side_m),
               (x + half_side_m, y + half_side_m), (x - half_side_m, y + half_side_m),
               (x - half_side_m, y - half_side_m)]
    cells = np.flatnonzero(make_mask([{"type": "Polygon", "coordinates": [corners]}],
                                     surface.shape, surface.prepared.affine))
    failed = sorted(set().union(*(roads.cell_roads.get(c, ()) for c in cells)))
    return "own_path_site", 1, roads.distances(failed)[None, :], len(failed), roads.lengths[failed].sum(), int(bool(failed))


def pack_edges(net):
    return np.array(sorted(net.edges), dtype=np.int32).reshape(-1, 2)


def bootstrap_pvalue(draws):
    """Two-sided bootstrap p-value from Monte Carlo difference draws around zero."""
    draws = np.asarray(draws, dtype=float)
    n = draws.size
    if n == 0:
        return math.nan
    ties = 0.5 * float(np.sum(draws == 0))
    p_le = (float(np.sum(draws < 0)) + ties + 1.0) / (n + 1.0)
    p_ge = (float(np.sum(draws > 0)) + ties + 1.0) / (n + 1.0)
    return float(min(1.0, 2.0 * min(p_le, p_ge)))


def holm_adjust(p_values):
    """Holm-Bonferroni step-down adjusted p-values preserving input order."""
    m = len(p_values)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        candidate = (m - rank) * float(p_values[idx])
        running = min(1.0, max(running, candidate))
        adjusted[idx] = running
    return adjusted


def paired_intervals(samples, budgets):
    """Resample initial conditions and shared triplets, keeping all 15 pairs together."""
    rows = []
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    for budget in budgets:
        group = samples.get(("physarum", budget, "shared_squares", 3))
        if not group:
            continue
        reachable = np.stack([np.isfinite(s.distances) for s in group])
        seeds, trials = reachable.shape[:2]
        seed_weights = rng.multinomial(seeds, np.full(seeds, 1/seeds), size=BOOTSTRAP_DRAWS)/seeds
        trial_weights = rng.multinomial(trials, np.full(trials, 1/trials), size=BOOTSTRAP_DRAWS)/trials
        for method in ("astar", "mst", "kmb", "terrain"):
            control = samples.get((method, budget, "shared_squares", 3))
            if not control:
                continue
            other = np.isfinite(control[0].distances)
            for metric, reducer in (("reachable_share", np.mean), ("all_connected_share", np.all)):
                differences = (reducer(reachable, axis=-1).astype(float)
                               - reducer(other, axis=-1).astype(float)) * 100
                draws = np.sum((seed_weights @ differences)*trial_weights, axis=1)
                lo, hi = np.quantile(draws, [.025, .975])
                rows.append(dict(budget_km=budget, reference=method, metric=metric,
                                 difference_pp=differences.mean(), lower_95_pp=lo, upper_95_pp=hi,
                                 p_value=bootstrap_pvalue(draws)))
    adjusted = holm_adjust([row["p_value"] for row in rows])
    for row, p_adj in zip(rows, adjusted):
        row["p_holm"] = p_adj
    return rows


def detour_example(surface, net, origin, destination):
    """Remove the road containing the halfway point of the intact geometric path."""
    before, d0, midpoint = _geometric_midpoint(surface, net.edges, origin, destination)
    roads = RoadGraph(surface, net)
    idx = next(i for i, chain in enumerate(roads.chains) if midpoint in path_edges(chain))
    closed = roads.chains[idx]
    lengths = {e: surface.length(*e) / 1000 for e in net.edges - path_edges(closed)}
    distances, parents = graph_distances(adjacency_for(lengths), lengths, origin)
    after = [destination]
    while after[-1] != origin:
        after.append(parents[after[-1]])
    return before, after[::-1], closed, dict(before_km=d0, after_km=distances[destination], lost_km=roads.lengths[idx])


def summarize_ring_separation(measured, budgets):
    rows = []
    methods = ("physarum", "astar", "mst", "kmb", "terrain")
    for budget in budgets:
        for method in methods:
            group = [r for r in measured if r["method"] == method and r["budget_km"] == budget
                     and r.get("ring_sep_median_m") is not None]
            if not group:
                continue
            meds = np.array([r["ring_sep_median_m"] for r in group], dtype=float)
            vulns = np.array([r["ring_vulnerable_share"] for r in group], dtype=float)
            vkm = np.array([r["ring_vulnerable_km"] for r in group], dtype=float)
            ekm = np.array([r["ring_eval_km"] for r in group], dtype=float)
            rkm = np.array([r["ring_km"] for r in group], dtype=float)
            n = len(group)
            rows.append(dict(
                method=method,
                budget_km=budget,
                networks=n,
                ring_sep_median_m_mean=float(meds.mean()),
                ring_sep_median_m_sd=float(meds.std(ddof=1)) if n > 1 else None,
                ring_sep_median_m_min=float(meds.min()),
                ring_sep_median_m_max=float(meds.max()),
                ring_vulnerable_share_mean=float(vulns.mean()),
                ring_vulnerable_share_sd=float(vulns.std(ddof=1)) if n > 1 else None,
                ring_vulnerable_share_min=float(vulns.min()),
                ring_vulnerable_share_max=float(vulns.max()),
                ring_vulnerable_km_mean=float(vkm.mean()),
                ring_eval_km_mean=float(ekm.mean()),
                ring_km_mean=float(rkm.mean()),
            ))
    return rows


def run(experiment, output, budgets, first_seed, nseeds, trials, failure_seed, area_seed,
        guide_mode=None, ring_separation_m=None, cached_skeletons=None, write_outputs=True):
    if min(nseeds, trials) < 1 or min(first_seed, failure_seed, area_seed) < 0:
        raise ValueError("Число испытаний и сетей должно быть положительным, seed — неотрицательным")
    surface, config = experiment.base, experiment.config
    opts = budget_options(config, budgets, guide_mode=guide_mode, ring_separation_m=ring_separation_m)
    budgets = opts["budgets_km"]
    routes, reference = reference_paths(surface, experiment.cache)
    route_options = [routes[key] for key in sorted(routes)]
    hull_m = station_hull_distance(surface, surface.allowed)
    remote = (hull_m > REMOTE_M).ravel()
    centres, fixed = common_footprints(surface, hull_m, trials, area_seed)
    station_pairs = list(combinations(range(len(surface.nodes)), 2))
    xy = np.column_stack(np.divmod(np.array(surface.nodes), surface.w))
    direct = np.array([np.linalg.norm(xy[i]-xy[j])*surface.cell/1000 for i,j in station_pairs])
    ids = [t["id"] for t in surface.terminals]
    ca = next((p for p,(i,j) in enumerate(station_pairs) if {ids[i],ids[j]} == {"C","A"}), None)
    ba_nodes = (surface.nodes[ids.index("B")], surface.nodes[ids.index("A")]) if {"B", "A"} <= set(ids) else None
    measured, details, feasible, samples, hit_counts = [], [], [], defaultdict(list), defaultdict(int)
    stored, example = {}, {}
    energy_settings = config.settings["rover"]

    def observe(method, seed, budget, net, ring_km=None, trace_remote=None, ring_sep=None, ring_legs=None):
        key = dict(method=method, seed=seed, budget_km=budget)
        metrics, _ = evaluate(surface, net, reference, energy_settings)
        graph = RoadGraph(surface, net)
        intact = graph.distances()
        edges = pack_edges(net)
        remote_km = sum(surface.length(u,v)*(int(remote[u])+int(remote[v]))/2000 for u,v in edges)
        two_routes = graph.two_route_share(surface, net.attached)
        if budget and (two_routes != 1 or not all(np.isfinite(graph.distances([r])).all()
                                                  for r in range(len(graph.chains)))):
            raise ValueError(f"Не пройдена проверка всех одиночных разрывов: {key}")
        sep_median = ring_sep["ring_sep_median_m"] if ring_sep else None
        vuln_share = ring_sep["ring_vulnerable_share"] if ring_sep else None
        vuln_km = ring_sep["ring_vulnerable_km"] if ring_sep else None
        eval_km = ring_sep["ring_eval_km"] if ring_sep else None
        ring_share = (ring_km / metrics["TL_km"]) if (ring_km is not None and metrics["TL_km"]) else None
        added_astar_km = (metrics["TL_km"] - ring_km) if ring_km is not None else None
        built = dict(TL_km=metrics["TL_km"], weighted_energy_kWh=metrics["weighted_energy_kWh"],
                     road_count=len(graph.chains), two_route_share=two_routes, remote_km=remote_km,
                     ring_km=ring_km, ring_share=ring_share, added_astar_km=added_astar_km,
                     ring_sep_median_m=sep_median, ring_vulnerable_share=vuln_share)
        measured.append(dict(**key, **built, all_connected=bool(np.isfinite(intact).all()),
                             ring_vulnerable_km=vuln_km, ring_eval_km=eval_km,
                             ca_km=intact[ca] if ca is not None else None, trace_remote_share=trace_remote))
        def record(damage, cuts, distances, lost, km, hits):
            sample = Observation(built, distances, intact, lost, km)
            group = (method, budget, damage, cuts)
            samples[group].append(sample)
            if hits is not None:
                hit_counts[group] += hits
            row = summarize([sample], direct)
            details.append(dict(**key, damage=damage, cuts=cuts, **row,
                                trials_hit=hits, ca_km=(float(distances[:, ca].mean()) if ca is not None else None)))
        for damage, cuts, distances, lost, km in graph.scenarios(COUNTS, trials, failure_seed, None):
            record(damage, cuts, distances, lost, km, None if damage=="intact" else len(distances))
        for result in geographic_scenarios(graph, surface.w, centres, fixed, opts["zone_half_cells"]):
            record(*result)
        if ba_nodes is not None:
            record(*own_path_site_scenario(surface, net, graph, *ba_nodes))
        if budget:
            stored[f"{method}_{seed}_{budget:g}"] = edges
            if ring_sep is not None and seed in ("", first_seed) and budget == max(budgets):
                vuln_edges = ring_sep["vulnerable_edges"]
                example[f"vulnerable_{method}_{budget:g}"] = (
                    np.array(sorted(vuln_edges), dtype=np.int32).reshape(-1, 2)
                )
                ring_all = set().union(*(ring_legs or ()))
                example[f"ring_{method}_{budget:g}"] = (
                    np.array(sorted(ring_all), dtype=np.int32).reshape(-1, 2)
                )
        elif seed in ("", first_seed):
            example[method] = edges

    def planned(method, seed, guide):
        designs = budget_networks(
            surface, guide, reference, route_options, budgets,
            tolerance=opts["tolerance_fraction_below"],
            guide_range_m=opts["guide_range_m"],
            guide_penalty=opts["guide_penalty"],
            ring_separation_m=opts["ring_separation_m"],
            guide_mode=opts["guide_mode"],
        )
        square_side_m = opts["square_side_cells"] * surface.cell
        ring_sep_cache = None
        for budget, design in designs.items():
            feasible.append(dict(method=method, seed=seed, budget_km=budget, feasible=design is not None,
                                 length_km=design.length_km if design else None,
                                 selected_mask=design.route_mask if design else None))
            if design is not None:
                if ring_sep_cache is None:
                    ring_sep_cache = ring_separation_metrics(surface, design.ring_legs, square_side_m)
                observe(method, seed, budget, design.network, design.ring_km,
                        ring_sep=ring_sep_cache, ring_legs=design.ring_legs)

    for method in ("astar", "mst", "kmb"):
        net = Network(baseline_edges(method, surface, routes, reference), set(surface.nodes))
        if write_outputs:
            observe(method, "", 0, net)
        planned(method, "", net.edges)
    planned("terrain", "", None)
    settings = dict(config.settings["agents"], exploration_steps=STEPS)
    settings.pop("spawn_hull_margin_m", None)
    settings.pop("territory_falloff_m", None)
    local = dict(settings, spawn_hull_margin_m=SCOUT_MARGIN_M, territory_falloff_m=TERRITORY_FALLOFF_M)
    skeletons = {} if cached_skeletons is None else cached_skeletons
    for seed in range(first_seed, first_seed+nseeds):
        for method, growth in (("global_skeleton", settings), ("local_skeleton", local)):
            if not write_outputs and method == "global_skeleton":
                continue
            if (method, seed) in skeletons:
                net, trace_copy, share = skeletons[(method, seed)]
            else:
                model = SlimeMoldSimulation(surface, growth, np.random.default_rng(seed), growth["decay_rate"],
                                            food_cache=experiment.food_cache)
                for _ in range(STEPS):
                    model.step()
                net = extract_network(surface, model.trace, growth["connector_m"], "skeleton_core")
                total_trace = model.trace.sum(dtype=np.float64)
                share = model.trace.ravel()[remote].sum(dtype=np.float64)/total_trace if total_trace else 0
                trace_copy = model.trace.copy() if seed == first_seed else None
                skeletons[(method, seed)] = (net, trace_copy, share)
            if write_outputs:
                observe(method, seed, 0, net, trace_remote=share)
                if seed == first_seed and trace_copy is not None:
                    example[method+"_trace"] = trace_copy
            if method == "local_skeleton":
                planned("physarum", seed, net.edges)
        print(f"Проверены сети {seed-first_seed+1}/{nseeds}", flush=True)

    summary = []
    for group, observations in samples.items():
        method, budget, damage, cuts = group
        row = summarize(observations, direct)
        summary.append(dict(method=method, budget_km=budget, damage=damage, cuts=cuts, **row,
                            trials_hit=hit_counts.get(group)))
    if not write_outputs:
        return dict(summary=summary, feasible=feasible, measured=measured, skeletons=skeletons,
                    samples=samples, opts=opts)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output/"comparison.csv", summary)
    write_csv(output/"by_network.csv", details)
    write_csv(output/"networks.csv", measured)
    write_csv(output/"feasibility.csv", feasible)
    write_csv(output/"ring_separation.csv", summarize_ring_separation(measured, budgets))
    write_csv(output/"paired_intervals.csv", paired_intervals(samples, budgets))
    write_csv(output/"area_centres.csv", [dict(trial=j+1, **{f"cell_{i+1}":int(c) for i,c in enumerate(row)})
                                         for j,row in enumerate(centres)])
    save_npz(output/"networks.npz", **stored)
    example_key = f"physarum_{first_seed}_{budgets[0]:g}"
    case = None
    if ca is not None and example_key in stored:
        net = Network(set(map(tuple, stored[example_key].tolist())), set(surface.nodes))
        before, after, closed, case = detour_example(surface, net, surface.nodes[ids.index("C")],
                                                     surface.nodes[ids.index("A")])
        example.update(ca_before=before, ca_after=after, ca_closed=closed)
        case.update(seed=first_seed, budget_km=budgets[0], origin="C", destination="A")
    save_npz(output/"example.npz", nodes=np.array(surface.nodes), **example)
    write_json(output/"protocol.json", dict(steps=STEPS, agents=settings["agents"], first_seed=first_seed,
        seeds=nseeds, trials=trials, failure_seed=failure_seed, area_seed=area_seed, cuts=list(COUNTS),
        config_sha256=config.sha256, surface_signature=surface.signature(), versions=experiment.versions,
        budget_km=budgets, tolerance_fraction_below=opts["tolerance_fraction_below"], cell_m=surface.cell,
        scout_margin_m=SCOUT_MARGIN_M, territory_falloff_m=TERRITORY_FALLOFF_M, remote_threshold_m=REMOTE_M,
        guide_range_m=opts["guide_range_m"], guide_penalty=opts["guide_penalty"],
        ring_separation_m=opts["ring_separation_m"], guide_mode=opts["guide_mode"],
        centre_margin_m=CENTRE_MARGIN_M,
        square_side_cells=opts["square_side_cells"], square_side_m=opts["square_side_cells"]*surface.cell,
        own_path_site_pair=["B", "A"], own_path_site_side_m=2*SITE_HALF_SIDE_M,
        legacy_fixed_site_xy_m=FIXED_XY, fixed_site_xy_m=FIXED_XY,
        fixed_site_side_m=2*SITE_HALF_SIDE_M, fixed_site_cells=fixed.tolist(),
        native_cost_route_pairs=list(sorted(routes)), example=case, bootstrap_seed=BOOTSTRAP_SEED,
        bootstrap_draws=BOOTSTRAP_DRAWS,
        mandatory="all terminals connected after removing each individual road",
        primary="fraction of reachable terminal pairs after three common geographic squares",
        selection="minimum mean intact geometric distance among in-band unions; ties by length then route mask"))
    return dict(summary=summary, feasible=feasible, measured=measured, skeletons=skeletons,
                samples=samples, opts=opts)


def run_sensitivity(experiment, output, budgets, first_seed, nseeds, trials, failure_seed, area_seed,
                    guide_mode=None, separations_m=None, cached_skeletons=None, base_result=None):
    opts = budget_options(experiment.config, budgets, guide_mode=guide_mode)
    separations = list(separations_m if separations_m is not None else opts["sensitivity_separations_m"])
    skeletons = {} if cached_skeletons is None else cached_skeletons
    rows = []
    for sep in separations:
        if (base_result is not None
                and math.isclose(sep, base_result["opts"]["ring_separation_m"], abs_tol=1e-9)
                and opts["guide_mode"] == base_result["opts"]["guide_mode"]):
            res = base_result
        else:
            res = run(experiment, output, opts["budgets_km"], first_seed, nseeds, trials, failure_seed,
                      area_seed, guide_mode=opts["guide_mode"], ring_separation_m=sep,
                      cached_skeletons=skeletons, write_outputs=False)
            skeletons = res["skeletons"]
        feas_counts = defaultdict(lambda: [0, 0])
        for rec in res["feasible"]:
            key = (rec["method"], rec["budget_km"])
            feas_counts[key][1] += 1
            feas_counts[key][0] += int(bool(rec["feasible"]))
        for row in res["summary"]:
            if row["budget_km"] and row["damage"] == "shared_squares" and row["cuts"] == 3:
                ok, total = feas_counts[(row["method"], row["budget_km"])]
                rows.append(dict(
                    ring_separation_m=sep,
                    guide_mode=opts["guide_mode"],
                    method=row["method"],
                    budget_km=row["budget_km"],
                    feasible_networks=ok,
                    expected_networks=total,
                    **{k: v for k, v in row.items() if k not in ("method", "budget_km", "damage", "cuts")},
                ))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "sensitivity_separation.csv", rows)
    return rows
