# NSGA-II package v3 (folder 117, 22 Oct 2026): what differs from folder 113

Folder 113 (`113_EVCAR_NSGA2_CALIBRATION_PACKAGE_20261022_v1`) is not changed. This copy is the one both machines use
(Computer A searches 1 and 2, computer B search 3 and the random search), so that code, templates, thresholds and the
parameter file are byte identical on both (the combine refuses different templates or parameter hashes).

| Item | Folder 113 | v3 |
|---|---|---|
| code/ (calibrate, combine, common, core, extract, objectives, run_one, figures) | as written | unchanged (same bytes) |
| inputs/ thresholds | as written | unchanged |
| templates/ | folder 111 copies with Computer A provenance paths | the portable templates of the folder 114 bundles (same functional values; only provenance, results_dir, thresholds and lines paths differ, and the package overrides those) |
| engine | V19E with both hook patches (planned) | V19F = V19E plus both hook patches, tree `d70de4cb...` |
| parameter file | `configs/calibration_parameters_default.json` (kept) | `configs/calibration_parameters_V19F_TAIL12_20261022.json`: the same values plus the layer 1 tail in `evcar_v19_extra_switches` |
| machine plan | `configs/machine_plan_default.json` (kept; old split) | `configs/machine_plan_v3_20261022.json`: Computer A searches 1 and 2; computer B search 3 and random streams 20261201, 20261202; plus `plan_v3_*_only.json` for one part at a time |
| references | run by the package | run by the package on V19F with the tail (`code_v3/evcar_nsga_refs_only.py` runs them on their own; same task keys as `run`) |
| dry run | none | `code_v3/evcar_nsga_dryrun.py` (no simulation) |
| history | ORDER_HOST_A.md, ORDER_HOST_B.md, control/PACKAGE_SHA256SUMS.txt, smoke test | moved to `history_113/` (the orders name V19E and the old split; they are history, not instructions) |

## Decisions applied

- 2a and 2b: objectives as in folder 113 (UF term clipped at 0; reliability and wait signed; stress relative to each
  district's own normal). No parameter changed.
- Point 4: the layer 1 tail ON in every NSGA run (`evcar_v19.v19e.layer1_tail`: enabled, hours 12.0), including the normal
  and no EVCAR references, validation, holdout and the final evaluation. **NSGA only difference:** the Direction 1
  production runs (folder 114, 995 runs) had it OFF. Methods drawn from Direction 1 next to the NSGA front therefore
  ran without the tail.
- Point 3: Computer A free space guard 10 GiB (command line `--min-free-gib 10`; the parameter file keeps 25 GiB, which
  the computer B uses), so the parameter hash is the same on both machines.
- Lines: the final normal lines of block N, SHA-256 `31bfbc19ebc0edb07a37dbf8cd16fd6d6cff99ca1926b44d045647b68ae48fc3`.

Always pass `--params configs/calibration_parameters_V19F_TAIL12_20261022.json`: without it the code falls back to the
folder 113 default (tail OFF). The scripts `run_nsga_v3.sh` (bundle root) always pass it and check its SHA-256.
