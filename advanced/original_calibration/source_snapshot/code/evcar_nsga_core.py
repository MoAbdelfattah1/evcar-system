"""The EVCAR study NSGA-II calibration (folder 113): the optimiser mechanics, independent of the simulator.

Ported from the V17 package (tools/nsga2_core.py: Deb constraint domination, fast non dominated sort, crowding
distance, environmental selection, binary tournament, bounded SBX, bounded polynomial mutation, one deterministic random
stream per seed and generation) and from V20 (tools/offline_resume_gate.py: exact hypervolume for minimisation;
tools/continue_adaptive.py: the stop rule HV(g) / HV(g - 5) - 1 < 1 %). Changes: any number of genes (13 here); the
stream tags name the search kind; the knee selection rule agreed for the EVCAR study (largest distance from the line or plane
through the extreme points of the front).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Mapping, Sequence

import numpy as np

TAG_INIT = 0x494E4954     # 'INIT'
TAG_OFFSPRING = 0x4E534741  # 'NSGA'
TAG_RANDOM = 0x52414E44   # 'RAND'


@dataclass(frozen=True)
class Candidate:
    candidate_id: str
    genes: tuple
    objectives: tuple
    violation: float
    extra: Mapping = field(default_factory=dict)

    @property
    def feasible(self) -> bool:
        return self.violation == 0.0


def rng_for(seed: int, index: int, tag: int) -> np.random.Generator:
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence([int(seed), int(index), int(tag)])))


def random_genes(seed: int, index: int, tag: int, size: int, n_genes: int) -> list[list[float]]:
    rng = rng_for(seed, index, tag)
    return [[float(x) for x in rng.random(n_genes)] for _ in range(size)]


# ------------------------------------------------------------------------------------------------ domination
def constraint_dominates(a: Candidate, b: Candidate) -> bool:
    if a.feasible and not b.feasible:
        return True
    if b.feasible and not a.feasible:
        return False
    if not a.feasible:
        return a.violation < b.violation
    return dominates(a.objectives, b.objectives)


def dominates(a: Sequence[float], b: Sequence[float]) -> bool:
    return all(x <= y for x, y in zip(a, b)) and any(x < y for x, y in zip(a, b))


def fast_non_dominated_sort(cands: Sequence[Candidate]) -> list[list[int]]:
    dominated = [set() for _ in cands]
    counts = [0] * len(cands)
    first = []
    for p, a in enumerate(cands):
        for q, b in enumerate(cands):
            if p == q:
                continue
            if constraint_dominates(a, b):
                dominated[p].add(q)
            elif constraint_dominates(b, a):
                counts[p] += 1
        if counts[p] == 0:
            first.append(p)
    fronts, current = [], sorted(first)
    while current:
        fronts.append(current)
        nxt = []
        for p in current:
            for q in sorted(dominated[p]):
                counts[q] -= 1
                if counts[q] == 0:
                    nxt.append(q)
        current = sorted(set(nxt))
    assert sum(len(f) for f in fronts) == len(cands)
    return fronts


def crowding_distance(front: Sequence[int], cands: Sequence[Candidate]) -> dict[int, float]:
    if not front:
        return {}
    if len(front) <= 2:
        return {i: math.inf for i in front}
    result = {i: 0.0 for i in front}
    for axis in range(len(cands[front[0]].objectives)):
        order = sorted(front, key=lambda i: (cands[i].objectives[axis], cands[i].candidate_id))
        lo, hi = cands[order[0]].objectives[axis], cands[order[-1]].objectives[axis]
        if hi - lo <= 1e-15:
            continue
        result[order[0]] = result[order[-1]] = math.inf
        for k in range(1, len(order) - 1):
            if math.isinf(result[order[k]]):
                continue
            result[order[k]] += (cands[order[k + 1]].objectives[axis] - cands[order[k - 1]].objectives[axis]) / (hi - lo)
    return result


def rank_and_crowding(cands):
    ranks, dist = {}, {}
    for r, front in enumerate(fast_non_dominated_sort(cands)):
        ranks.update({i: r for i in front})
        dist.update(crowding_distance(front, cands))
    return ranks, dist


def environmental_selection(cands: Sequence[Candidate], size: int) -> list[Candidate]:
    selected = []
    for front in fast_non_dominated_sort(cands):
        if len(selected) + len(front) <= size:
            selected.extend(front)
            continue
        d = crowding_distance(front, cands)
        order = sorted(front, key=lambda i: (-d[i], cands[i].candidate_id))
        selected.extend(order[: size - len(selected)])
        break
    return [cands[i] for i in selected]


def _tournament(rng, cands, ranks, dist) -> int:
    a, b = (int(v) for v in rng.integers(0, len(cands), size=2))
    if ranks[a] != ranks[b]:
        return a if ranks[a] < ranks[b] else b
    if dist[a] != dist[b]:
        return a if dist[a] > dist[b] else b
    if cands[a].candidate_id == cands[b].candidate_id:
        return a
    return a if float(rng.random()) < 0.5 else b


def bounded_sbx(rng, p1, p2, *, eta=15.0, probability=0.9):
    x1, x2 = np.asarray(p1, float), np.asarray(p2, float)
    c1, c2 = x1.copy(), x2.copy()
    if float(rng.random()) > probability:
        return tuple(c1), tuple(c2)
    for i, (v1, v2) in enumerate(zip(x1, x2)):
        if float(rng.random()) > 0.5 or abs(v1 - v2) <= 1e-14:
            continue
        low, high = sorted((float(v1), float(v2)))
        u = float(rng.random())
        beta = 1.0 + 2.0 * low / (high - low)
        alpha = 2.0 - beta ** (-(eta + 1.0))
        bq = (u * alpha) ** (1.0 / (eta + 1.0)) if u <= 1.0 / alpha else (1.0 / (2.0 - u * alpha)) ** (1.0 / (eta + 1.0))
        y1 = 0.5 * (low + high - bq * (high - low))
        beta = 1.0 + 2.0 * (1.0 - high) / (high - low)
        alpha = 2.0 - beta ** (-(eta + 1.0))
        bq = (u * alpha) ** (1.0 / (eta + 1.0)) if u <= 1.0 / alpha else (1.0 / (2.0 - u * alpha)) ** (1.0 / (eta + 1.0))
        y2 = 0.5 * (low + high + bq * (high - low))
        y1, y2 = float(np.clip(y1, 0.0, 1.0)), float(np.clip(y2, 0.0, 1.0))
        if float(rng.random()) <= 0.5:
            y1, y2 = y2, y1
        c1[i], c2[i] = y1, y2
    return tuple(c1), tuple(c2)


def bounded_polynomial_mutation(rng, x, *, eta=20.0, probability=None):
    m = np.asarray(x, float)
    p = 1.0 / len(m) if probability is None else float(probability)
    for i, v in enumerate(m):
        if float(rng.random()) > p:
            continue
        u = float(rng.random())
        power = 1.0 / (eta + 1.0)
        if u <= 0.5:
            delta = (2.0 * u + (1.0 - 2.0 * u) * (1.0 - float(v)) ** (eta + 1.0)) ** power - 1.0
        else:
            delta = 1.0 - (2.0 * (1.0 - u) + 2.0 * (u - 0.5) * float(v) ** (eta + 1.0)) ** power
        m[i] = float(np.clip(float(v) + delta, 0.0, 1.0))
    return tuple(float(v) for v in m)


def make_offspring(parents: Sequence[Candidate], *, seed: int, generation: int, size: int, ops: Mapping,
                   mutation_probability: float) -> list[list[float]]:
    """One deterministic offspring batch: the stream depends only on (seed, generation), so an interrupted
    generation is rebuilt exactly on resume."""
    rng = rng_for(seed, generation, TAG_OFFSPRING)
    ranks, dist = rank_and_crowding(parents)
    out = []
    while len(out) < size:
        a = parents[_tournament(rng, parents, ranks, dist)]
        b = parents[_tournament(rng, parents, ranks, dist)]
        c1, c2 = bounded_sbx(rng, a.genes, b.genes, eta=float(ops["sbx_eta"]), probability=float(ops["sbx_probability"]))
        for c in (c1, c2):
            if len(out) >= size:
                break
            out.append(list(bounded_polynomial_mutation(rng, c, eta=float(ops["mutation_eta"]),
                                                        probability=mutation_probability)))
    return out


# ------------------------------------------------------------------------------------------------ hypervolume
def nondominated(points):
    unique = sorted({tuple(float(x) for x in p) for p in points})
    return [p for i, p in enumerate(unique) if not any(dominates(o, p) for j, o in enumerate(unique) if j != i)]


def hypervolume_min(points, reference) -> float:
    """Exact dominated hypervolume for minimisation (recursive sweep; V20 offline_resume_gate.hypervolume_min)."""
    ref = tuple(float(v) for v in reference)
    kept = [tuple(float(v) for v in p) for p in points if all(v < r for v, r in zip(p, ref))]
    if not kept:
        return 0.0
    front = nondominated(kept)
    if len(ref) == 1:
        return max(0.0, ref[0] - min(p[0] for p in front))
    xs = sorted({p[0] for p in front if p[0] < ref[0]})
    vol = 0.0
    for i, lo in enumerate(xs):
        hi = xs[i + 1] if i + 1 < len(xs) else ref[0]
        if hi <= lo:
            continue
        vol += (hi - lo) * hypervolume_min([p[1:] for p in front if p[0] <= lo], ref[1:])
    return float(vol)


def normalise(point, lower, upper):
    return tuple((float(v) - lo) / (hi - lo) if hi > lo else 0.0 for v, lo, hi in zip(point, lower, upper))


def archive_hypervolume(feasible_objectives, lower, upper, reference_point) -> tuple[float, int]:
    front = nondominated(feasible_objectives)
    pts = [normalise(p, lower, upper) for p in front]
    return hypervolume_min(pts, [reference_point] * len(lower)), len(front)


def hv_growth(hv_now: float, hv_before: float | None) -> float | None:
    if hv_before is None or hv_before <= 0:
        return None
    return hv_now / hv_before - 1.0


# ------------------------------------------------------------------------------------------------ selection
def knee_index(objs: Sequence[Sequence[float]]) -> tuple[int, dict]:
    """Knee of a non dominated set: objectives normalised by the set's own minima and maxima; the extreme points are
    the members with the smallest value of each objective; the knee is the member with the largest distance from the
    line (2 objectives) or plane (3) through the extremes, on the side of the ideal point. Ties: the smaller sum of
    normalised objectives, then the lower index. Fallback (fewer than 3 members or a degenerate plane): the member
    nearest to the ideal point (flagged)."""
    P = np.asarray(objs, float)
    m = P.shape[1]
    lo, hi = P.min(axis=0), P.max(axis=0)
    span = np.where(hi > lo, hi - lo, 1.0)
    N = (P - lo) / span
    info = {"normalisation_min": lo.tolist(), "normalisation_max": hi.tolist()}
    if len(P) < 3:
        k = int(np.lexsort((np.arange(len(N)), N.sum(axis=1)))[0])
        info["rule"] = "fallback_nearest_ideal_too_few_points"
        return k, info
    ext = [int(np.lexsort((N.sum(axis=1), N[:, j]))[0]) for j in range(m)]
    E = N[ext]
    try:
        if m == 2:
            a, b = E[0], E[1]
            d = b - a
            if np.linalg.norm(d) < 1e-12:
                raise np.linalg.LinAlgError
            n = np.array([d[1], -d[0]])
            n = n / np.linalg.norm(n)
            if np.dot(n, np.zeros(2) - a) < 0:   # orient the normal towards the ideal point (0, 0)
                n = -n
            dist = (N - a) @ n
        else:
            w = np.linalg.solve(E, np.ones(m))
            dist = (1.0 - N @ w) / np.linalg.norm(w)
    except np.linalg.LinAlgError:
        k = int(np.argmin(np.linalg.norm(N, axis=1)))
        info["rule"] = "fallback_nearest_ideal_degenerate_extremes"
        return k, info
    order = np.lexsort((np.arange(len(N)), N.sum(axis=1), -np.round(dist, 12)))
    k = int(order[0])
    info.update({"rule": "knee_max_distance_to_extremes", "extreme_members": ext, "distance": dist.tolist()})
    return k, info


def weighted_choice(objs, weights) -> int:
    P = np.asarray(objs, float)
    lo, hi = P.min(axis=0), P.max(axis=0)
    N = (P - lo) / np.where(hi > lo, hi - lo, 1.0)
    s = N @ np.asarray(weights, float)
    return int(np.lexsort((np.arange(len(s)), np.round(s, 12)))[0])
