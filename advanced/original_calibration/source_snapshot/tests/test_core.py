#!/usr/bin/env python3
"""Unit checks of the decoder, the optimiser mechanics, the hypervolume, the knee and the objective scaling (no
simulation). Usage: python3 -B tests/test_core.py"""
import itertools
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "code"))
import evcar_nsga_common as C  # noqa: E402
import evcar_nsga_core as K  # noqa: E402
import evcar_nsga_objectives as O  # noqa: E402

P = C.load_parameters()
fails = []


def check(cond, msg):
    print(("ok   " if cond else "FAIL ") + msg)
    if not cond:
        fails.append(msg)


# decoder: floors, grid, monotone, boundaries
rng = np.random.default_rng(1)
for _ in range(5000):
    d = C.decode(list(rng.random(13)), P)
    for vec in (d["alpha_near_normal"], d["alpha_stressed"]):
        ok = (vec[0] >= 0.8 - 1e-12 and vec[1] >= 0.5 - 1e-12 and vec[2] >= 0.1 - 1e-12 and vec[3] >= 0.1 - 1e-12
              and all(vec[i] >= vec[i + 1] for i in range(3)) and all(abs(v * 10 - round(v * 10)) < 1e-9 for v in vec))
        if not ok:
            fails.append(f"allowance vector {vec}")
            break
    o = d["openings_by_stress_level"]
    if not (1.0 >= o["near_normal"] >= o["moderate"] >= o["heavy"] >= 0.0):
        fails.append(f"openings {o}")
    b1, b2 = d["stress_boundaries"]
    if not (0.0 <= b1 <= b2 <= 1.0):
        fails.append(f"boundaries {b1} {b2}")
check(not fails, "5000 random decodes respect floors, 10 % grid, monotone allowances and openings, 0 <= b1 <= b2 <= 1")
d0 = C.decode([0.0] * 13, P)
d1 = C.decode([1.0] * 13, P)
check(d0["alpha_near_normal"] == [0.8, 0.5, 0.1, 0.1] and d1["alpha_near_normal"] == [1.0, 1.0, 1.0, 1.0],
      f"extremes of the allowance genes: {d0['alpha_near_normal']} and {d1['alpha_near_normal']}")
check(d0["openings_by_stress_level"]["heavy"] == 0.0 and d1["openings_by_stress_level"]["near_normal"] == 1.0,
      "extremes of the opening genes 0.0 and 1.0")
# each grid level receives the same share of [0, 1]
levels = [C._level(g, 0.5, 1.0, 0.1) for g in np.linspace(0, 1, 60001)]
counts = {v: levels.count(v) for v in sorted(set(levels))}
check(len(counts) == 6 and max(counts.values()) - min(counts.values()) <= 2, f"low class levels equally likely {counts}")

# policy file and phenotype
pol = C.policy_file(d0, policy_id="x", provenance={})
check(pol["knee"]["evcar_nsga"]["hook_version"] == "evcar_nsga_hook_v1" and pol["phenotype_sha256"] == C.phenotype_hash(d0),
      "policy file carries the hook block and the phenotype hash")

# hypervolume: 2D exact
hv = K.hypervolume_min([(0.0, 0.5), (0.5, 0.0)], [1.0, 1.0])
check(abs(hv - 0.75) < 1e-12, f"2D hypervolume 0.75 ({hv})")
hv3 = K.hypervolume_min([(0.5, 0.5, 0.5)], [1.0, 1.0, 1.0])
check(abs(hv3 - 0.125) < 1e-12, f"3D hypervolume 0.125 ({hv3})")

# knee: convex front, knee at the bend
front = [(0.0, 1.0), (0.1, 0.4), (0.2, 0.2), (0.4, 0.1), (1.0, 0.0)]
k, info = K.knee_index(front)
check(k == 2, f"knee of a convex front is the bend (index {k}, rule {info['rule']})")

# constraint domination and environmental selection
a = K.Candidate("a", (0.1,) * 13, (0.2, 10.0), 0.0)
b = K.Candidate("b", (0.2,) * 13, (0.1, 5.0), 0.0)
c = K.Candidate("c", (0.3,) * 13, (0.0, 0.0), 0.5)
check(K.constraint_dominates(b, a) and K.constraint_dominates(a, c) and not K.constraint_dominates(c, a),
      "Deb constraint domination: feasible before infeasible, then Pareto")
sel = K.environmental_selection([a, b, c], 2)
check([x.candidate_id for x in sel] == ["b", "a"], f"environmental selection {[x.candidate_id for x in sel]}")

# offspring deterministic per (seed, generation)
par = [K.Candidate(f"p{i}", tuple(np.random.default_rng(i).random(13)), (float(i), float(10 - i)), 0.0) for i in range(6)]
o1 = K.make_offspring(par, seed=7, generation=3, size=6, ops=P["operators"], mutation_probability=1 / 13)
o2 = K.make_offspring(par, seed=7, generation=3, size=6, ops=P["operators"], mutation_probability=1 / 13)
o3 = K.make_offspring(par, seed=7, generation=4, size=6, ops=P["operators"], mutation_probability=1 / 13)
check(o1 == o2 and o1 != o3 and all(0 <= g <= 1 for x in o1 for g in x), "offspring reproducible per seed and generation")

# objective scaling: normal -> 0, no EVCAR -> 1
n = {"outage": {"uf_p95": 0.30, "reliability_on_arrival": 0.95, "attempt_wait_p95_min": 0.0}}
x = {"outage": {"uf_p95": 0.41, "reliability_on_arrival": 0.51, "attempt_wait_p95_min": 94.0}}
t_n = O.service_terms(n, n, x, P)
t_x = O.service_terms(x, n, x, P)
check(all(abs(t_n[k]) < 1e-12 for k in O.TERM_KEYS) and all(abs(t_x[k] - 1) < 1e-12 for k in O.TERM_KEYS),
      "service terms: matched normal = 0, no EVCAR = 1")
mid = {"outage": {"uf_p95": 0.25, "reliability_on_arrival": 0.87, "attempt_wait_p95_min": 14.5}}
t_m = O.service_terms(mid, n, x, P)
Ps = {**P, "objectives": {**P["objectives"], "clip_below_normal": False}}
t_m = O.service_terms(mid, n, x, Ps)
check(abs(t_m["uf_p95_increase"] - (-0.05 / 0.11)) < 1e-12
      and abs(t_m["reliability_on_arrival_drop"] - 0.08 / 0.44) < 1e-12,
      f"default signed terms: UF below normal = {t_m['uf_p95_increase']:.4f} (< 0); reliability drop "
      f"{t_m['reliability_on_arrival_drop']:.4f}")
Pc = {**P, "objectives": {**P["objectives"], "clip_below_normal": True}}
t_c = O.service_terms(mid, n, x, Pc)
check(t_c["uf_p95_increase"] == 0.0, "option clip_below_normal: UF below normal counts as 0")
t_d = O.service_terms(mid, n, x, P)
check(t_d["uf_p95_increase"] == 0.0 and t_d["reliability_on_arrival_drop"] > 0,
      "default per term clipping: UF clipped, reliability and wait signed")

print("ALL PASS" if not fails else f"{len(fails)} FAILURES")
sys.exit(1 if fails else 0)
