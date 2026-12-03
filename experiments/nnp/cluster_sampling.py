"""Sample connected triples and quartets with the original multiple-importance proposals."""

import math

import numpy as np

TEACHER_RC = 3.4 * np.sqrt(6.0)
STAR_RADII = (4.8, 6.0, TEACHER_RC)
WALK_RADIUS = 5.0
PAIR_EDGES = np.array([0.0, 3.4, 3.8, 4.5, 5.0, 6.0, 7.0, TEACHER_RC])
PAIR_DRAWS = 12
DRAW_COUNTS = (24, 12, 10, 8, 24)
RNG_SEED = 160241


def distances(x, box):
    delta = x[:, None] - x[None]
    delta -= box * np.rint(delta / box)
    return np.sqrt(np.einsum("ijk,ijk->ij", delta, delta))


def restricted_graphs(distance, radii):
    return [(distance > 0) & (distance < radius) for radius in radii]


def pair_groups(distance, rng):
    i, j = np.triu_indices(len(distance), k=1)
    r = distance[i, j]
    pairs, weights, strata = [], [], []
    for g, (lo, hi) in enumerate(zip(PAIR_EDGES[:-1], PAIR_EDGES[1:], strict=True)):
        candidates = np.flatnonzero((r >= lo) & (r < hi))
        n = min(len(candidates), PAIR_DRAWS)
        if not n:
            continue
        choose = rng.choice(candidates, size=n, replace=False)
        pairs.extend(zip(i[choose], j[choose]))
        weights.extend([len(candidates) / n] * n)
        strata.extend([g] * n)
    return np.asarray(pairs), np.asarray(weights), np.asarray(strata)


def walk_templates(k):
    # Subsets of each cardinality having the specified terminal vertex.
    templates = {}
    for n in range(2, k + 1):
        for j in range(k):
            masks = [mask for mask in range(2**k) if mask.bit_count() == n and mask & (1 << j)]
            templates[n, j] = np.array(masks, dtype=int)
    return templates


def walk_probability(groups, walk, degree, templates):
    # DP over the visited mask and the terminal vertex sums over every
    # orientation of every Hamiltonian path through the sampled atom set.
    count, k = groups.shape
    adj = walk[groups[:, :, None], groups[:, None, :]]
    transition = adj / np.maximum(degree[groups, None], 1)
    dp = np.zeros((count, 2**k, k))
    for j in range(k):
        dp[:, 1 << j, j] = 1 / len(walk)
    for length in range(2, k + 1):
        for j in range(k):
            masks = templates[length, j]
            previous = dp[:, masks - (1 << j), :]
            dp[:, masks, j] = np.einsum("bmi,bi->bm", previous, transition[:, :, j])
    return dp[:, -1].sum(axis=1)


def candidate_sets(k, neighborhoods, walk_neighbors, rng):
    n_atoms = len(walk_neighbors)
    groups = [rng.choice(n_atoms, k, replace=False) for _ in range(DRAW_COUNTS[0])]
    source = [0] * len(groups)
    for g, (neighbors, budget) in enumerate(zip(neighborhoods, DRAW_COUNTS[1:4], strict=True), 1):
        eligible = [i for i in range(n_atoms) if len(neighbors[i]) >= k - 1]
        if eligible:
            for center in rng.choice(eligible, budget):
                others = rng.choice(neighbors[center], k - 1, replace=False)
                groups.append(np.append(others, center))
                source.append(g)
    for _ in range(DRAW_COUNTS[-1]):
        path = [int(rng.integers(n_atoms))]
        while len(path) < k:
            options = walk_neighbors[path[-1]]
            if not len(options):
                break
            site = int(options[rng.integers(len(options))])
            if site in path:
                break
            path.append(site)
        if len(path) == k:
            groups.append(path)
            source.append(4)
    return np.sort(np.asarray(groups), axis=1), np.array(source)


def connected(groups, graph):
    adj = graph[groups[:, :, None], groups[:, None, :]]
    reach = np.zeros(groups.shape, dtype=bool)
    reach[:, 0] = True
    for _ in range(1, groups.shape[1]):
        reach |= np.any(reach[:, :, None] & adj, axis=1)
    return reach.all(axis=1)


def group_stats(groups, stars, degrees, walk, walk_degree, binom, templates):
    n_atoms = len(walk)
    ngroup, k = groups.shape
    total_prob = np.full(ngroup, DRAW_COUNTS[0] / math.comb(n_atoms, k))
    multiplicity = []
    for graph, degree, budget in zip(stars, degrees, DRAW_COUNTS[1:4], strict=True):
        ns = binom[degree, k - 1]
        eligible = np.count_nonzero(ns > 0)
        adj = graph[groups[:, :, None], groups[:, None, :]]
        is_center = adj.sum(axis=2) == k - 1
        multiplicity.append(is_center.sum(axis=1))
        if eligible:
            total_prob += budget / eligible * np.sum(is_center / np.maximum(ns[groups], 1), axis=1)
    total_prob += DRAW_COUNTS[-1] * walk_probability(groups, walk, walk_degree, templates)
    return 1 / total_prob, np.asarray(multiplicity)


def sample_groups(frame, xyz, box):
    """Return group indices and count weights; seed is local to the source frame."""
    rng = np.random.default_rng(np.random.SeedSequence([RNG_SEED, int(frame)]))
    dist = distances(xyz, box)
    stars = restricted_graphs(dist, STAR_RADII)
    walk = restricted_graphs(dist, [WALK_RADIUS])[0]
    neighbors = [[np.flatnonzero(row) for row in graph] for graph in stars]
    walk_neighbors = [np.flatnonzero(row) for row in walk]
    degrees = [graph.sum(axis=1) for graph in stars]
    walk_degree = walk.sum(axis=1)
    # Pair strata were sampled first in the original draw; advance the same RNG.
    pair_groups(dist, rng)
    binom = np.array(
        [[math.comb(n, r) if n >= r else 0 for r in range(4)] for n in range(len(xyz) + 1)],
        dtype=np.int64,
    )
    for k in (3, 4):
        groups, _ = candidate_sets(k, neighbors, walk_neighbors, rng)
        groups = groups[connected(groups, stars[-1])]
        weight, _ = group_stats(groups, stars, degrees, walk, walk_degree, binom, walk_templates(k))
        yield k, groups, weight
