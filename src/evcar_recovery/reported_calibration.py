"""Recreate the paper’s calibration values from its recorded observations.

The policy cloud, feasible Pareto set and parallel-axis values are analysed
without running the optimiser or vehicles. The author-selected candidate stays
explicit. Reference files are opened only after all values have been calculated.
"""
from __future__ import annotations
from ._reported_paths import guard_output

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

CENS = 156.0
CASES = ["D3_H024", "D5_H024"]
METHODS = ["adaptive_fuzzy_v2", "expert_system_v2", "rolling_horizon_full_v3", "distributed_mpc_admm_v3", "auction_clearing_v3"]
SETTINGS = ["alpha_near_normal_critical", "alpha_near_normal_low", "alpha_near_normal_medium", "alpha_near_normal_high",
            "alpha_stressed_critical", "alpha_stressed_low", "alpha_stressed_medium", "alpha_stressed_high",
            "opening_near_normal", "opening_moderate", "opening_heavy", "b1", "b2"]
OBJECTIVES = [f"{case}_{kind}" for case in CASES for kind in ("service", "recovery_h")]

def load_archive(archive_path: Path):
    A = pd.read_csv(archive_path)
    assert len(A) == 2100 and not A.failed_run.any()
    return A


def pareto_mask(d, xcol="service", ycol="recovery_h"):
    f = d.feasible.to_numpy()
    P = d[[xcol, ycol]].to_numpy()
    m = np.zeros(len(d), bool)
    idx = np.where(f)[0]
    Q = P[idx]
    for k, i in enumerate(idx):
        dom = np.all(Q <= Q[k], axis=1) & np.any(Q < Q[k], axis=1)
        m[i] = not dom.any()
    return m


def run_points(runs_path: Path):
    R = pd.read_parquet(runs_path)
    R = R[R.root == 42]

    def ref(case):
        return R[(R.source == "D1") & (R.arm == "NO_EVCAR") & (R.case == case)].iloc[0]

    def score(c, x):
        uf = max(0.0, c.outage_uf - c.n_outage_uf) / max(x.outage_uf - x.n_outage_uf, .01)
        ro = (c.n_outage_roa - c.outage_roa) / max(x.n_outage_roa - x.outage_roa, .01)
        wa = (c.outage_w95 - c.n_outage_w95) / max(x.outage_w95 - x.n_outage_w95, 1.0)
        rec = float(c.rec_h) if c.recovered else CENS
        return (uf + ro + wa) / 3, rec, (not c.recovered)

    sel = {m: ("D1", "FULL", m) for m in METHODS}
    sel["c06_tailoff"] = ("F123OFF", "FULL", "nsga_c06")
    sel["c06"] = ("F123T12", "FULL", "nsga_c06")           # tail on: the policy shown in the paper
    out = {}
    for name, (src, arm, m) in sel.items():
        d = {}
        for case in CASES:
            rows = R[(R.source == src) & (R.arm == arm) & (R.method == m) & (R.case == case)]
            assert len(rows) == 1, (name, case, len(rows))
            s, r, cen = score(rows.iloc[0], ref(case))
            d[case] = dict(service=s, recovery_h=r, censored=cen)
        d["train"] = dict(service=np.mean([d[c]["service"] for c in CASES]),
                          recovery_h=np.mean([d[c]["recovery_h"] for c in CASES]))
        out[name] = d
    d = {}
    for case in CASES:
        x = ref(case)
        d[case] = dict(service=1.0, recovery_h=float(x.rec_h) if x.recovered else CENS, censored=not x.recovered)
    d["train"] = dict(service=1.0, recovery_h=np.mean([d[c]["recovery_h"] for c in CASES]))
    out["no_evcar"] = d
    return out


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _parallel_values(archive: pd.DataFrame):
    """Return original axis coordinates and reader units for all candidates.

    Settings retain their recorded 0–1 shares/scores. Charge-allowance labels
    express those shares as percentages. Service uses the original normal=0,
    no-recovery-system=1 scale; recovery uses hours and the 156-hour censor.
    """
    service = {c: archive[f"{c}_service"].to_numpy() for c in CASES}
    service_top = float(np.floor(min(v.min() for v in service.values()) * 10.0) / 10.0)
    service_bottom = 1.0
    assert max(v.max() for v in service.values()) < service_bottom
    assert abs(service_top - (-0.7)) < 1e-9

    def y_service(value):
        return 1 - (np.asarray(value, float) - service_top) / (service_bottom - service_top)

    def y_recovery(hours):
        return 1 - np.asarray(hours, float) / CENS

    coordinates = archive[["candidate_id", "phenotype"]].copy()
    for column in SETTINGS:
        coordinates[column] = np.asarray(archive[column], float)
    for column in OBJECTIVES:
        coordinates[column] = y_service(archive[column]) if column.endswith("service") else y_recovery(archive[column])
    is_selected = archive["_selected"].to_numpy()
    drawn = archive.loc[archive.pareto & ~is_selected].drop_duplicates("phenotype").index
    coordinates["drawn_in_parallel_panel"] = coordinates.index.isin(drawn) | is_selected
    coordinates["line_class"] = np.where(is_selected, "selected", np.where(archive.pareto, "pareto", "not_drawn"))
    axis_rows = []
    for column in SETTINGS + OBJECTIVES:
        if column.startswith("alpha_"):
            unit, lo, hi = "fraction of requested top-up; labels in percent", 0.0, 1.0
        elif column.startswith("opening_"):
            unit, lo, hi = "opening share; labels show minimum free chargers", 0.0, 1.0
        elif column in ("b1", "b2"):
            unit, lo, hi = "relative stress score", 0.0, 1.0
        elif column.endswith("service"):
            unit, lo, hi = "service loss; normal=0, no recovery system=1", service_top, service_bottom
        else:
            unit, lo, hi = "hours; censored at run horizon", 0.0, CENS
        axis_rows.append({"axis": column, "unit": unit, "lower_value": lo, "upper_value": hi,
                          "direction": "higher coordinate is better" if column in OBJECTIVES else "recorded 0–1 setting"})
    opening_ticks = [{"opening_share": o, "minimum_free_chargers": math.ceil(round(1.0 / o, 9))}
                     for o in (1.0, 0.5, 0.4, 0.3, 0.2, 0.1)]
    return coordinates, axis_rows, opening_ticks, y_service, y_recovery


def analyse(input_root: Path, output: Path, check_reference: bool = True) -> dict:
    """Write calibration plot values and checks to a new output directory.

    ``input_root`` is the recorded-analysis edition’s release folder. Its
    calibration subfolder contains the untouched archive and measured training
    references. Expected front/policy fixtures are assertions only; they do not
    supply any calculated point, selected parameter or plotted coordinate.
    """
    guard_output(output,input_root)
    input_root, output = Path(input_root).resolve(), Path(output).resolve()
    if output == input_root or input_root in output.parents:
        raise ValueError("Choose an output directory outside the read-only input edition.")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {output}")
    folder = input_root / "calibration"
    paths = {"archive": folder / "archive_by_generation.csv", "training": folder / "runs125.parquet",
             "selection": folder / "selection.json"}
    for path in paths.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    selection = json.loads(paths["selection"].read_text())
    if selection["training_cases"] != CASES or selection["root_seed"] != 42:
        raise ValueError("This calculation requires the original D3/D5 24-hour, root42 training observations.")
    archive = load_archive(paths["archive"])
    archive["pareto"] = pareto_mask(archive)
    selected_mask = archive.candidate_id == selection["candidate_id"]
    if int(selected_mask.sum()) != 1:
        raise ValueError("The recorded author-selected candidate must occur exactly once.")
    archive["_selected"] = selected_mask
    selected = archive.loc[selected_mask].iloc[0]
    assert bool(selected.pareto)
    points = run_points(paths["training"])
    # Original Figure3 gate: tail-on and tail-off retain the calibration score.
    for name in ("c06", "c06_tailoff"):
        assert abs(selected.service - points[name]["train"]["service"]) < 1e-9
        assert abs(selected.recovery_h - points[name]["train"]["recovery_h"]) < 1e-9
    front = archive.loc[archive.pareto].drop_duplicates("phenotype").copy()
    step = archive.loc[archive.pareto, ["service", "recovery_h"]].drop_duplicates().sort_values(["service", "recovery_h"])
    parallel, axes, opening_ticks, y_service, y_recovery = _parallel_values(archive)
    decoded = {"alpha_near_normal": [float(selected[c]) for c in SETTINGS[:4]],
               "alpha_stressed": [float(selected[c]) for c in SETTINGS[4:8]],
               "openings_by_stress_level": {label: float(selected[c]) for label, c in zip(("near_normal", "moderate", "heavy"), SETTINGS[8:11])},
               "stress_boundaries": [float(selected.b1), float(selected.b2)],
               "stress_measure": selection["stress_measure"]}
    chosen = {"candidate_id": str(selected.candidate_id), "phenotype_sha256": str(selected.phenotype),
              "selection": selection["selection"], "decoded": decoded,
              "objectives": {"service": float(selected.service), "recovery_h": float(selected.recovery_h)}}
    marker_rows = []
    for case in CASES:
        marker_rows.extend([
            {"case": case, "kind": "normal", "service": 0.0, "recovery_h": 0.0,
             "service_axis_coordinate": float(y_service(0.0)), "recovery_axis_coordinate": float(y_recovery(0.0))},
            {"case": case, "kind": "no_recovery_system", "service": points["no_evcar"][case]["service"],
             "recovery_h": points["no_evcar"][case]["recovery_h"],
             "service_axis_coordinate": float(y_service(points["no_evcar"][case]["service"])),
             "recovery_axis_coordinate": float(y_recovery(points["no_evcar"][case]["recovery_h"]))}])
    point_rows = [{"method": name, "case": case, **values} for name, cases in points.items() for case, values in cases.items()]
    result = {"schema": "evcar-reported-calibration-analysis-v1", "stage": "recorded observation analysis; no optimiser or vehicle simulation",
              "archive_rows": len(archive), "search_slots": {str(k): int(v) for k, v in archive.groupby("search").size().items()},
              "pareto_rows": int(archive.pareto.sum()), "pareto_phenotypes": len(front),
              "parallel_drawn_rows": int(parallel.drawn_in_parallel_panel.sum()),
              "selected": chosen, "input_sha256": {name: _sha256(path) for name, path in paths.items()},
              "reference_checked": bool(check_reference),
              "auxiliary_training_reference_scope": "Original helper crosschecks include five baseline controllers and c06 variants. The Figure 3 draws archive/Pareto/selected policy points and normal/no-recovery markers; these auxiliary controller scores are not additional published comparisons."}

    # All numerical outputs above are calculated before opening either fixture.
    if check_reference:
        expected = input_root / "expected" / "calibration"
        original_front = pd.read_csv(expected / "final_front.csv")
        original_policy = json.loads((expected / "AUTHOR_POLICY_c06.json").read_text())
        assert set(front.phenotype) == set(original_front.phenotype)
        assert chosen["candidate_id"] == original_policy["provenance"]["candidate_id"]
        assert chosen["phenotype_sha256"] == original_policy["phenotype_sha256"]
        assert decoded == original_policy["decoded"]
        result["reference_checks"] = {"front_phenotype_set_exact": True, "author_selected_candidate_exact": True,
                                      "selected_phenotype_exact": True, "selected_decoded_parameters_exact": True,
                                      "original_training_objective_gate_1e-9": True}
        result["expected_sha256"] = {p.name: _sha256(p) for p in (expected / "final_front.csv", expected / "AUTHOR_POLICY_c06.json")}
        result["all_checks_pass"] = True
    output.mkdir(parents=True, exist_ok=True)
    archive.drop(columns=["_selected"]).to_csv(output / "calibration_points.csv", index=False)
    front.drop(columns=["_selected"]).to_csv(output / "calibration_pareto.csv", index=False)
    step.to_csv(output / "calibration_pareto_steps.csv", index=False)
    parallel.to_csv(output / "calibration_parallel_coordinates.csv", index=False)
    pd.DataFrame(point_rows).to_csv(output / "calibration_auxiliary_training_reference_checks.csv", index=False)
    pd.DataFrame(marker_rows).to_csv(output / "calibration_reference_markers.csv", index=False)
    pd.DataFrame(axes).to_csv(output / "calibration_axis_definitions.csv", index=False)
    pd.DataFrame(opening_ticks).to_csv(output / "calibration_opening_ticks.csv", index=False)
    (output / "calibration_selected_policy.json").write_text(json.dumps(chosen, indent=2, allow_nan=False) + "\n")
    (output / "calibration_summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result
