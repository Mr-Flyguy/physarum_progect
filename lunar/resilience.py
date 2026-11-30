"""Road outages on fixed networks of the Aristarchus plateau."""

from collections import defaultdict
from dataclasses import dataclass
from importlib.metadata import version

import networkx as nx
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

from .network import (RESERVE_COST_FACTOR, RESERVE_RADIUS_CELLS, Network, SlimeMoldSimulation,
                           Surface, adjacency_for, baseline_edges, edge, evaluate, pair_road_network,
                           extract_network, reference_paths, trace_corridors)
from .surface import write_csv, write_json


METHOD_NAMES = {
    "astar": "A*", "mst": "MST", "kmb": "KMB", "physarum_reserve": "Physarum с резервом",
    "physarum_primary": "Physarum без резерва", "astar_reserve": "A* с резервом",
}


def road_chains(edges, terminals):
    """Partition physical edges at junctions, dead ends and attached terminals."""
    adjacent = adjacency_for(edges)
    stops = set(terminals) | {u for u, neighbours in adjacent.items() if len(neighbours) != 2}
    used, chains = set(), []

    def follow(start, neighbour):
        chain = [start]
        u, v = start, neighbour
        while edge(u, v) not in used:
            used.add(edge(u, v))
            chain.append(v)
            if v in stops:
                break
            a, b = adjacent[v]
            u, v = v, a if b == u else b
        if len(chain) > 1:
            chains.append(chain)

    for u in sorted(stops):
        for v in adjacent.get(u, ()):
            follow(u, v)
    # A component that is a ring without terminals still contributes built length.
    for u, v in sorted(edges - used):
        if (u, v) not in used:
            follow(u, v)
    return chains


class RoadGraph:
    def __init__(self, surface, network):
        self.chains = road_chains(network.edges, network.attached)
        junctions = set(surface.nodes)
        for chain in self.chains:
            junctions.update((chain[0], chain[-1]))
        indices = {u: i for i, u in enumerate(sorted(junctions))}
        self.terminals = [indices[u] for u in surface.nodes]
        self.pairs = np.triu_indices(len(self.terminals), 1)
        attached = np.array([u in network.attached for u in surface.nodes])
        self.attached_pairs = attached[self.pairs[0]] & attached[self.pairs[1]]
        self.lengths = np.zeros(len(self.chains))
        self.cell_exposure = defaultdict(float)
        self.cell_roads = defaultdict(set)
        for i, chain in enumerate(self.chains):
            for u, v in zip(chain, chain[1:]):
                length = surface.length(u, v) / 1000
                self.lengths[i] += length
                for node in (u, v):
                    self.cell_exposure[node] += length / 2
                    self.cell_roads[node].add(i)
                r, c = divmod(u, surface.w)
                nr, nc = divmod(v, surface.w)
                if r != nr and c != nc:
                    # Surface.valid also forbids a diagonal when either side cell closes.
                    self.cell_roads[r * surface.w + nc].add(i)
                    self.cell_roads[nr * surface.w + c].add(i)

        # An intermediate vertex per road keeps parallel roads independently removable.
        self.first_road = len(indices)
        rows, cols, weights = [], [], []
        for i, (chain, length) in enumerate(zip(self.chains, self.lengths), self.first_road):
            for u in {indices[chain[0]], indices[chain[-1]]}:
                rows.extend((u, i))
                cols.extend((i, u))
                weights.extend((length / 2, length / 2))
        size = len(indices) + len(self.chains)
        self.graph = coo_matrix((weights, (rows, cols)), shape=(size, size)).tocsr()

    def two_route_share(self, surface, attached):
        """Fraction of all terminal pairs with two edge-disjoint roads through the network."""
        graph = nx.MultiGraph()
        graph.add_nodes_from(surface.nodes)
        graph.add_edges_from((chain[0], chain[-1]) for chain in self.chains)
        graph.remove_edges_from(list(nx.bridges(graph)))
        robust_pairs = 0
        for component in nx.connected_components(graph):
            count = len(component & attached & set(surface.nodes))
            robust_pairs += count * (count - 1) // 2
        return robust_pairs / len(self.pairs[0])

    def distances(self, failed=()):
        graph = self.graph
        if len(failed):
            graph = graph.copy()
            for road in failed:
                row = self.first_road + road
                graph.data[graph.indptr[row]:graph.indptr[row + 1]] = np.inf
        distances = dijkstra(graph, directed=True, indices=self.terminals)[:, self.terminals][self.pairs]
        distances[~self.attached_pairs] = np.inf
        return distances

    def spatial_failures(self, closed):
        return [i for i, chain in enumerate(self.chains)
                if any(not closed.valid(u, v) for u, v in zip(chain, chain[1:]))]

    def random_failures(self, counts, trials, failure_seed, weights, impacted):
        rng = np.random.default_rng(failure_seed)
        size = len(weights)
        probabilities = weights / weights.sum() if size else None
        samples = {k: np.empty((trials, len(self.pairs[0]))) for k in counts}
        road_counts = defaultdict(int)
        lost_lengths = defaultdict(float)
        for trial in range(trials):
            outages = rng.choice(size, size=min(size, max(counts)), p=probabilities, replace=False)
            for k, matrix in samples.items():
                failed = sorted({road for unit in outages[:k] for road in impacted[unit]})
                matrix[trial] = self.distances(failed)
                road_counts[k] += len(failed)
                lost_lengths[k] += self.lengths[failed].sum()
        for k, matrix in samples.items():
            yield k, matrix, road_counts[k] / trials, lost_lengths[k] / trials

    def scenarios(self, counts, trials, failure_seed, closed):
        yield "intact", 0, self.distances()[None, :], 0, 0.0
        roads = [(i,) for i in range(len(self.chains))]
        cells = sorted(self.cell_exposure)
        weights = np.array([self.cell_exposure[u] for u in cells])
        for name, exposure, impacted in (("random_roads", self.lengths, roads),
                                        ("random_cells", weights, [self.cell_roads[u] for u in cells])):
            for result in self.random_failures(counts, trials, failure_seed, exposure, impacted):
                yield (name, *result)
        if closed is not None:
            failed = self.spatial_failures(closed)
            yield "shared_site", None, self.distances(failed)[None, :], len(failed), self.lengths[failed].sum()


@dataclass
class Observation:
    built: dict
    distances: np.ndarray
    intact: np.ndarray
    failed: float
    failed_km: float


def summarize(observations, direct):
    distances = np.concatenate([o.distances for o in observations])
    reachable = np.isfinite(distances)
    observed = int(reachable.sum())
    detour_sum = 0.0
    for o in observations:
        extra = np.zeros_like(o.distances)
        np.subtract(o.distances, o.intact, where=np.isfinite(o.distances), out=extra)
        detour_sum += extra.sum()
    means = {}
    for name in observations[0].built:
        values = [o.built[name] for o in observations if o.built[name] is not None]
        means[name] = float(np.mean(values)) if values else None
    energy = [o.built["weighted_energy_kWh"] for o in observations if np.isfinite(o.built["weighted_energy_kWh"])]
    weights = [len(o.distances) for o in observations]
    share_sd = np.std([np.isfinite(o.distances).mean() for o in observations], ddof=1) if len(observations) > 1 else None
    return dict(networks=len(observations), trials=len(distances), pair_observations=distances.size,
                reachable_pairs=observed, reachable_share=observed / distances.size,
                all_connected_share=reachable.all(axis=1).mean(),
                mean_reachable_km=distances[reachable].mean() if observed else None,
                mean_detour_reachable_km=detour_sum / observed if observed else None,
                mean_all_pairs_km=distances.mean(), geometric_efficiency=(direct / distances).mean(),
                reachable_share_network_sd=share_sd,
                mean_roads_lost=np.average([o.failed for o in observations], weights=weights),
                mean_failed_road_km=np.average([o.failed_km for o in observations], weights=weights),
                energy_finite_networks=len(energy), weighted_energy_finite_mean_kWh=np.mean(energy) if energy else None,
                networks_hit=sum(o.failed > 0 for o in observations), **means)


def trace_networks(surface, settings, seed, food_cache):
    model = SlimeMoldSimulation(surface, settings, np.random.default_rng(seed),
                                settings["decay_rate"], food_cache=food_cache)
    for _ in range(settings["exploration_steps"]):
        model.step()
    corridors = trace_corridors(surface, model.trace)
    routes, _ = reference_paths(corridors)
    return {"physarum_primary": pair_road_network(corridors, routes),
            "physarum_reserve": pair_road_network(corridors, routes, reserves=True)}


def skeleton_networks(surface, settings, seed, food_cache, steps):
    model = SlimeMoldSimulation(surface, settings, np.random.default_rng(seed),
                                settings["decay_rate"], food_cache=food_cache)
    networks = {}
    for step in steps:
        while model.step_count < step:
            model.step()
        networks[f"skeleton_{step}"] = extract_network(surface, model.trace, settings["connector_m"],
                                                       mode="skeleton_core")
    return networks


def shared_site(experiment, baselines, pilot):
    from .cli import select_closure
    settings = experiment.config.settings["experiment"]
    common = set.intersection(*(network.edges for network in (*pilot.values(), *baselines.values())))
    selected = select_closure(experiment.base, common, settings["closure_half_side_m"])
    metadata = {"pilot_seed": settings["pilot_seed"], "candidate_edges": len(common),
                "half_side_m": settings["closure_half_side_m"]}
    if selected is None:
        return None, dict(metadata, status="no_common_site")
    pair, geometry, blocked, touched = selected
    closed = Surface(experiment.prepared, blocked=blocked)
    affected = {method: sum(not closed.valid(*e) for e in network.edges)
                for method, network in {**baselines, **pilot}.items()}
    if not all(affected.values()):
        raise ValueError("Выбранный участок должен затрагивать все пилотные сети")
    return closed, dict(metadata, status="selected", source_edge=list(pair), geometry=geometry,
                        cells_touched=touched, pilot_affected_edges=affected,
                        crs_wkt=experiment.prepared.crs.to_wkt())


def compare(experiment, output, first_seed, seed_count, trials, counts, failure_seed, skeleton_steps=None,
            extended_growth=False):
    surface = experiment.base
    config = experiment.config
    agents = config.settings["agents"]
    pilot_seed = config.settings["experiment"]["pilot_seed"]
    seeds = range(first_seed, first_seed + seed_count)
    if first_seed < 0 or seed_count < 1 or trials < 1 or failure_seed < 0:
        raise ValueError("Нужны неотрицательные seed и положительные числа сетей и испытаний")
    if not counts or min(counts) < 1 or len(set(counts)) != len(counts):
        raise ValueError("Числа отказов должны быть положительными и различными")
    if pilot_seed in seeds:
        raise ValueError("Пилотный seed должен быть вне проверочной серии")
    if extended_growth and (not skeleton_steps or max(skeleton_steps) <= agents["exploration_steps"]):
        raise ValueError("Продление роста требует --skeleton-steps с шагом позднее окончания роста")
    counts = sorted(counts)
    routes, reference = reference_paths(surface, experiment.cache)
    attached = {u for u in surface.nodes if surface.allowed.flat[u]}
    baselines = {method: Network(baseline_edges(method, surface, routes, reference), attached)
                 for method in ("astar", "mst", "kmb")}
    if skeleton_steps is None:
        baselines["astar_reserve"] = pair_road_network(surface, routes, reserves=True)
        names = METHOD_NAMES
        protocol = dict(protocol_version=1, trace_step=agents["exploration_steps"],
                        extraction="trace_routes_reserve", reserve_radius_cells=RESERVE_RADIUS_CELLS,
                        reserve_cost_factor=RESERVE_COST_FACTOR)
    else:
        if not skeleton_steps or min(skeleton_steps) < 1 or len(set(skeleton_steps)) != len(skeleton_steps):
            raise ValueError("Нужны различные положительные номера шагов")
        skeleton_steps = sorted(skeleton_steps)
        names = {m: METHOD_NAMES[m] for m in baselines}
        names.update({f"skeleton_{step}": f"Physarum · {step} шагов" for step in skeleton_steps})
        if extended_growth:
            names[f"growth_{skeleton_steps[-1]}"] = f"Physarum · {skeleton_steps[-1]} шагов роста"
        protocol = dict(protocol_version=2, trace_steps=skeleton_steps, extraction="skeleton_core",
                        exploration_steps=agents["exploration_steps"], connector_m=agents["connector_m"],
                        extended_exploration_steps=skeleton_steps[-1] if extended_growth else None,
                        networkx_version=version("networkx"))

    def grow(seed):
        if skeleton_steps is None:
            return trace_networks(surface, agents, seed, experiment.food_cache)
        networks = skeleton_networks(surface, agents, seed, experiment.food_cache, skeleton_steps)
        if extended_growth:
            last = skeleton_steps[-1]
            settings = dict(agents, exploration_steps=last)
            longer = skeleton_networks(surface, settings, seed, experiment.food_cache, [last])
            networks[f"growth_{last}"] = longer[f"skeleton_{last}"]
        return networks

    pilot = grow(pilot_seed)
    closed, site = shared_site(experiment, baselines, pilot)

    pair_indices = np.triu_indices(len(surface.nodes), 1)
    rows, cols = np.divmod(surface.nodes, surface.w)
    i, j = pair_indices
    direct = surface.cell * np.hypot(rows[i] - rows[j], cols[i] - cols[j]) / 1000
    groups, by_network = defaultdict(list), []

    def observe(method, network, seed):
        metrics, _ = evaluate(surface, network, reference, config.settings["rover"])
        roads = RoadGraph(surface, network)
        built = {name: metrics[name] for name in ("TL_km", "C", "E", "FT", "weighted_energy_kWh")}
        built["road_count"] = len(roads.chains)
        if skeleton_steps is not None:
            built["two_route_share"] = roads.two_route_share(surface, network.attached)
        intact = roads.distances()
        for scenario, k, distances, failed, failed_km in roads.scenarios(counts, trials, failure_seed, closed):
            sample = Observation(built, distances, intact, failed, failed_km)
            groups[method, scenario, k].append(sample)
            by_network.append(dict(method=method, seed=seed, damage=scenario, requested_cuts=k,
                                   **summarize([sample], direct)))

    for method, network in baselines.items():
        observe(method, network, None)
    for seed in seeds:
        for method, network in grow(seed).items():
            observe(method, network, seed)
        print(f"Отказы дорог: сеть {seed - first_seed + 1}/{seed_count} (seed {seed})", flush=True)

    summary, pairs = [], []
    scenario_order = ["intact", "random_roads", "random_cells", "shared_site"]
    for method, scenario, k in sorted(groups, key=lambda g: (scenario_order.index(g[1]), g[2] or 0,
                                                              list(names).index(g[0]))):
        observations = groups[method, scenario, k]
        key = dict(method=method, damage=scenario, requested_cuts=k)
        summary.append(dict(key, **summarize(observations, direct)))
        distances = np.concatenate([o.distances for o in observations])
        for col, (i, j) in enumerate(zip(*pair_indices)):
            pair = distances[:, col]
            reachable = np.isfinite(pair)
            pairs.append(dict(key, origin=surface.terminals[i]["id"], target=surface.terminals[j]["id"],
                              trials=len(pair), reachable_share=reachable.mean(),
                              mean_reachable_km=pair[reachable].mean() if reachable.any() else None,
                              mean_all_km=pair.mean()))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "comparison.csv", summary)
    write_csv(output / "by_network.csv", by_network)
    write_csv(output / "pairs.csv", pairs)
    write_json(output / "protocol.json", dict(**protocol, config_sha256=config.sha256, surface=surface.signature(),
               versions=experiment.versions, first_seed=first_seed, seeds=seed_count, failure_seed=failure_seed,
               trials_per_network=trials, cuts=counts, decay_rate=agents["decay_rate"], cell_m=surface.cell,
               methods=names, shared_site=site))
    return summary
