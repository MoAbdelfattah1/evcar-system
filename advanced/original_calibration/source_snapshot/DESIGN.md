# The EVCAR study NSGA-II calibration package: design as implemented (folder 113, 22 Oct 2026)

Every value the author
has not fixed is a parameter in `configs/calibration_parameters_default.json`. Nothing here has been run except the
TEST ONLY smoke test (`SMOKE_TEST_ONLY_20261022/`).

## 1. What is calibrated

The NSGA policy (`nsga2_offline_v3`) fills the same two slots as every other method: the charging allowance of the
District Agent and the district opening of the Redistribution Agent. The umbrella and the RA rules stay as in the
engine (V19D now, V19E for the calibration).

| # | Gene | Decoded value | Range and grid |
|---|---|---|---|
| 0 | a_near_critical | allowance, near normal district, critical SoC (< 20 %) | 0.8 to 1.0, 10 % grid |
| 1 | a_near_low | allowance, near normal, low SoC (20 to 40 %) | 0.5 to 1.0 |
| 2 | a_near_medium | allowance, near normal, medium SoC (40 to 70 %) | 0.1 to 1.0 |
| 3 | a_near_high | allowance, near normal, high SoC (>= 70 %) | 0.1 to 1.0 |
| 4 to 7 | a_stressed_critical, low, medium, high | allowance, stressed district (moderate or heavy) | as genes 0 to 3 |
| 8 | open_near_normal | opening of a near normal district (stress <= b1) | 0.0 to 1.0, 10 % grid |
| 9 | open_moderate | opening of a moderately stressed district (b1 < stress <= b2) | 0.0 to 1.0 |
| 10 | open_heavy | opening of a heavily stressed district (stress > b2) | 0.0 to 1.0 |
| 11 | b1 | boundary near normal / moderate | b1 = 1.0 x g, 0.01 grid |
| 12 | b2 | boundary moderate / heavy | b2 = b1 + (1.0 - b1) x g, 0.01 grid |

All genes lie in [0, 1]; each grid value receives the same share of [0, 1]. Rules (parameters):
- allowances made non increasing with the SoC class (critical >= low >= medium >= high) by a running minimum, so each
  gene keeps its meaning (`allowance_monotone = cummin`; option `sort`);
- openings made non increasing with the stress level (`opening_monotone = true`; the agreed meaning, section 154:
  a stressed district gets a smaller opening); `opening_min = 0.0`;
- stress = the district's stress relative to its own normal (`stress_measure = relative`: the V19E
  `evcar_v19.district_relative_stress` excess, 0 inside the normal lines). Option `envelope` = the V19D return to normal
  score against the controller thresholds file; the V19E builder found that score inert by scaling, so it is the
  fallback for V19D only.

The engine needs a hook for genes 8 to 12 (section 6).

## 2. Objectives (minimised; both relative to the same root's matched normal run)

Cases: training D3 24 h and D5 24 h, root 42; the candidate's value is the mean of both cases.

**(1) Service level during the outage** = mean of three scaled terms over the outage [onset, restoration):

| Term | Definition (c = candidate, n = matched normal run, x = no EVCAR, same case and root) |
|---|---|
| UF P95 increase | (UF95(c) - UF95(n)) / (UF95(x) - UF95(n)); UF95 = P95 over the outage half hours of the citywide charger weighted UF |
| on arrival reliability drop | (R(n) - R(c)) / (R(n) - R(x)); R = share of public arrivals that plugged in without waiting and did not time out |
| attempt wait P95 increase | (W(c) - W(n)) / (W(x) - W(n)); W = P95 of the attempt waits (V19 monitor definition) |

0 = matched normal, 1 = no EVCAR. Denominators have a floor (UF 0.01, reliability 0.01, wait 1 min). Clipping per
term (`clip_below_normal`): UF clipped at 0 (a UF below normal is fewer cars charging, not better service, and its
small no EVCAR scale would let it dominate); reliability and wait signed (below 0 = better than normal, naturally
bounded near -0.3). With every term clipped, 3 of the 4 smoke policies scored exactly 0 and the front had one point.
The definitions reproduce the folder 110 analysis exactly (test: largest difference 6e-17 on four stored runs).

**(2) Recovery time** = the engine's system recovery: stays back to normal, hours after power back
(`evcar_v19_recovery.stays_recovered`). Not recovered or not confirmed within the run: run end + 24 h, i.e. 156 h for the
9 day runs (power back at 84 h).

**(3) Option, OFF:** grid = mean of the scaled mean TLR increase and the scaled mean NVD increase over the outage.

## 3. Constraints (Deb constraint domination)

Per case, from the onset to the run end; violation = sum of normalised violations over constraints and cases.
- TLR <= 1.0 and NVD delta <= 0.057 in every half hour;
- no load shedding event (time, district) or relay trip (time, line) that the no EVCAR run of the same case and root
  does not have (`grid_events = exact`; option `count`);
- served public intentions formed after the onset >= 0.8 x no EVCAR;
- the engine's request accounting gate (`audit_request_actions`) passed.
A run that fails twice counts as infeasible with violation 100; 5 such failures stop the machine.

## 4. Search

- Population 20; generation 0 random; offspring by binary tournament (rank, crowding), SBX (eta 15, p 0.9) and
  polynomial mutation (eta 20, p 1/13); environmental selection of parents plus offspring (Deb 2002). One random
  stream per seed and generation, so every generation is rebuilt exactly after a stop.
- Stop: at least 15 and at most 30 generations; after generation g (g + 1 >= 15) stop when HV(g) / HV(g - 5) - 1 < 1 %
  on the cumulative feasible archive of that search (logic of V20 `tools/continue_adaptive.py`).
- Hypervolume: fixed bounds for every search (service 0 to 1, recovery 0 to 156 h), reference point 1.1.
- Three NSGA-II searches (seeds 20261101, 20261102, 20261103); random search baseline in two streams (20261201,
  20261202) of 300 evaluations each = 600 = the largest possible NSGA search; combine compares at equal evaluations.
- Identical decoded policies on the same case, root and engine are simulated once.

## 5. Selection and the paper's outputs

- Final front = non dominated feasible policies of the three NSGA searches together. Knee, fixed in advance: largest
  distance from the line through the two extreme points, objectives normalised by the front's own range.
- Weight sensitivity: the front member chosen by a normalised weighted sum for weights 0.1 to 0.9, and the knee after
  reweighting the three service terms (7 variants).
- Outputs of `evcar_nsga_combine.py`: archive per generation, hypervolume per generation per search and for the pooled
  random search, equal budget comparison, random search results, final front, `KNEE_POLICY.json`, weight
  sensitivity, objective rank correlation, references.
- `evcar_nsga_calibrate.py evaluate`: the knee on validation (D4 24 h) and holdout (D6 48 h), root 42, and the final
  evaluation over 5 roots; `score-runs`: the five fixed methods on the same axes.
- Figure scripts (`code/figures/`): front with all methods and no EVCAR, hypervolume convergence, parallel
  coordinates; each with `--mono`.

## 6. Engine hook (required)

See `engine_hook/APPLY_ENGINE_HOOK.md`. Part A (controller, `nsga2_offline.py`) on every engine; Part B (V19E wiring
of the relative stress into the openings dispatcher and the DA bridge) for the default `relative` measure.
`evcar_nsga_calibrate.py check` refuses an engine without a working hook.

## 7. Open parameters and their default values

1. Stress measure `relative` (V19E) instead of the V19D envelope score: needs Part B in V19E.
2. Per term clipping: UF clipped, reliability and wait signed.
3. Openings monotone in the stress level and allowed down to 0.0 (closed to managed cars; U1 stays exempt).
4. Stress boundary range 0 to 1.0 (the Fuzzy method's cap).
5. Served intentions cohort: public intentions formed after the onset (old V17 definition).
6. Smoke observation (TEST ONLY, one case, one root, 4 random policies): every EVCAR policy recovered 41 h after
   power back against 22.5 h for no EVCAR on D3 24 h (the known rebound), while three of the four served better than
   the matched normal during the outage (service -0.12 to -0.03; the fourth 0.19). Not a result; it shows that the recovery objective is live and opposes the service objective.
