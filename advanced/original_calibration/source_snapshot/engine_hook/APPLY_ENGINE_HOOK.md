# Engine hook for the NSGA policy (evcar_nsga_hook_v1): what it is and how to apply it

Prepared 22 Oct 2026 for the V19E builder. The calibration package does NOT edit any engine folder. The calibration
refuses to start (`evcar_nsga_calibrate.py check` and `run`) until the engine passes the hook test.

## Why a hook is needed

In V19D (and in the V19E snapshot of 22 Oct, 03:50), `nsga2_offline_v3` has a fixed stress switch (0.08) between its
near normal and stressed allowance vectors, and its opening hook returns 1.0 for every lit district. Five of the 13
agreed genes (the 3 openings and the 2 stress boundaries) would therefore have no effect.

## Part A (required on every engine): `nsga2_offline_evcar_nsga_hook_v1.patch`

One file: `src/evcn/recovery/v2/full/nsga2_offline.py` (identical in V19D and in the V19E snapshot; the patch was
dry run against both).

- New optional policy block `knee["evcar_nsga"]` = hook version, two stress boundaries b1 <= b2, one opening per stress
  level (near normal, moderate, heavy) on the 10 % grid, and the stress measure (`envelope` or `relative`).
- Without the block the controller behaves exactly as before (boundary 0.08, opening 1.0, same trace strings).
- DA: near normal allowance vector if the district's stress <= b1, otherwise the stressed vector.
- Openings: near normal (stress <= b1), moderate (b1 < stress <= b2), heavy (stress > b2); dark district 0.
- `stress_measure = envelope`: the return to normal score against the controller thresholds file (the score the V19D
  DA already uses). Works on V19D with Part A alone.
- `stress_measure = relative`: the V19E stress of the district relative to its own normal lines
  (`evcar_v19.district_relative_stress`, field `excess`). Needs Part B. Fail closed: without the wiring the controller
  raises an error (no silent fallback), so a miswired engine stops the calibration at its first run.

Reference copy of the patched file: `nsga2_offline.py.PATCHED_REFERENCE` (sha256 in `control/PACKAGE_SHA256SUMS.txt`).

## Part B (V19E only, needed for the default `relative` measure): `v19e_wiring_relative_stress_evcar_nsga_hook_v1.patch`

Made against the V19E snapshot of 22 Oct 2026, about 03:50 (`evcar_v19d_openings.py` sha256 321b76bd...,
`v2/bridge.py` sha256 4828741772...). V19E is still being built, so integrate by hand if the patch no longer applies.

1. `src/evcn/recovery/evcar_v19d_openings.py`, `compute_openings`: a branch before `elif cid in PER_DISTRICT:` that calls
   `ctrl.district_opening_relative(per_district[d], rel_all[d])` for `nsga2_offline_v3` when the V19E payload exists
   and the policy's measure is `relative` (the same `relative` values the fixed Expert and Fuzzy openings use).
2. `src/evcn/recovery/v2/bridge.py`, `update_v2_service_for_district`, just before `make_controller`: for
   `nsga2_offline_v3` with `evcar_v19.v19e.openings_fixed` on, compute the DA district's relative stress exactly as
   `agent_day._evcar_v19d_openings` does (last closed half hour `config['_latest_closed_recovery_qos']` against
   `config['_evcar_v19_normal_lines']`, day type of `24 (day - 1) + hour_in_day`) and pass its `excess` as
   `controller_cfg['evcar_nsga_relative_excess']`.

The V19E builder should confirm that `config` in the bridge is the scenario config that carries those two keys and
that `day` is the 1 based absolute day (as in `_evcar_v19d_openings`).

## How to apply (on a COPY or in the V19E build, never in a frozen engine)

```
cd <engine folder>
patch -p1 --dry-run < <PKG>/engine_hook/nsga2_offline_evcar_nsga_hook_v1.patch && patch -p1 < <PKG>/engine_hook/nsga2_offline_evcar_nsga_hook_v1.patch
patch -p1 --dry-run < <PKG>/engine_hook/v19e_wiring_relative_stress_evcar_nsga_hook_v1.patch && patch -p1 < <PKG>/engine_hook/v19e_wiring_relative_stress_evcar_nsga_hook_v1.patch
```

The engine tree hash changes; the new hash is the one to pin with `--expect-engine-sha256`.

## How to verify (no simulation, about 10 s)

```
python3 -B <PKG>/code/evcar_nsga_calibrate.py check --machine computer A --engine <engine> --output-root <OUT> --lines <final lines>
```

Expected: `engine NSGA hook (evcar_nsga_hook_v1, stress measure relative): PASS` (synthetic policy: three stress levels
give the openings 1.0, 0.5, 0.2 and the right DA vector; without wiring the controller refuses; the wiring is present),
then `--validate-only` valid for an NSGA, a no EVCAR and a normal configuration, then `CHECK PASS`.

Tested on 22 Oct 2026 (TEST ONLY copies in a temporary folder, not in any engine folder):
- V19D + Part A, measure envelope: PASS; the smoke test ran on this copy.
- V19E snapshot + Part A + Part B, measure relative: PASS (hook test and --validate-only only; no run).
- V19D without the hook: the check fails as it should (`MISSING OR FAILED`).
