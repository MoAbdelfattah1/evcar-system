"""Recreate the four-duration action figures from their original observations.

Full intention CSVs supply redistribution flows. Retained original agent summaries
supply measured allowance means and decision counts, as in the paper’s original
preparation script. No vehicle simulation or new policy evaluation is performed.
"""
from __future__ import annotations
from ._reported_paths import guard_output

import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .paper_metrics import actions as original

CASES = ["D4_H012", "D4_H024", "D4_H048", "D4_H120"]
SOC3 = ["critical", "low", "medium"]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _inside(root: Path, relative: str) -> Path:
    path = (root / relative).resolve()
    if root not in path.parents:
        raise ValueError(f"Analysis input is outside its edition: {relative}")
    return path


def _csv_stage(frame: pd.DataFrame) -> pd.DataFrame:
    """Preserve the original preparation CSV write/read before map arithmetic."""
    return pd.read_csv(io.StringIO(frame.to_csv(index=False)))


def _pct(value):
    return f"{value:.0f} %" if (value >= 9.95 or value == 0) else f"{value:.1f} %"


def _map_values():
    """Return the original map/table values and their displayed labels."""
    edge_rows, table_rows, summaries, labels = [], [], [], []
    for case in CASES:
        failed = original.FAILED[original.loc_of(case)]
        moved_rows, moved, dark, other, stats = original.flow_summary(case)
        summaries.append({"case": case, "total_intentions": int(original.FL.loc[original.FL.case == case, "n"].sum()),
                          "moved_to_powered_district": int(moved), "from_failed_district": int(dark.n.sum()),
                          "from_other_district": int(other.n.sum()), **{k: float(v) for k, v in stats.items()}})
        labels.append({"figure": "redistribution", "panel": "a", "case": case, "item": "moved",
                       "label": f"Moved: {stats['moved_pct']:.0f} %", "displayed": True})
        flows = moved_rows.groupby(["o", "d"]).n.sum()
        for (origin, destination), count in flows.sort_values(ascending=False).items():
            origin, destination = int(origin), int(destination)
            share = count / moved
            edge_rows.append({"case": case, "origin": f"D{origin}", "final": f"D{destination}",
                              "share_pct": 100 * share, "drawn": share >= 0.01,
                              "kind": "from the district without power" if origin in failed else "from another crowded district"})
    by_case = {r["case"]: r for r in summaries}
    for panel, keys in (("b", ["dark_pct", "other_pct"]), ("c", SOC3)):
        for case in CASES:
            for key in keys:
                value = by_case[case][key]
                table_rows.append({"panel": panel, "case": case, "item": key, "pct": value})
                labels.append({"figure": "redistribution", "panel": panel, "case": case, "item": key,
                               "label": _pct(value), "displayed": True})
    allowance_rows = []
    for case in CASES:
        failed = original.FAILED[original.loc_of(case)]
        values = original.adist(case)
        for district in range(1, 7):
            value = values[district]
            without_power = district in failed
            allowance_rows.append({"panel": "a", "case": case, "district": district,
                                   "without_power": without_power,
                                   "allowance_pct": 100 * value if np.isfinite(value) else np.nan})
            label = None if without_power else (f"D{district}\n{100 * value:.0f} %" if np.isfinite(value) else f"D{district}\nnone")
            labels.append({"figure": "charging_allowance", "panel": "a", "case": case,
                           "item": f"D{district}", "label": label, "displayed": not without_power})
    for panel, phase in (("b", "outage"), ("c", "next24")):
        for case in CASES:
            values = original.asoc(case, phase)
            for soc in SOC3:
                allowance, decisions = values[soc]
                value = allowance if decisions > 0 else np.nan
                allowance_rows.append({"panel": panel, "phase": phase, "case": case, "soc": soc,
                                       "allowance_pct": 100 * value if np.isfinite(value) else np.nan,
                                       "decisions": int(decisions)})
                labels.append({"figure": "charging_allowance", "panel": panel, "case": case, "item": soc,
                               "label": "none" if not np.isfinite(value) else f"{100 * value:.0f} %", "displayed": True})
    return (pd.DataFrame(edge_rows), pd.DataFrame(table_rows), pd.DataFrame(allowance_rows),
            pd.DataFrame(summaries), pd.DataFrame(labels))


def _expected_labels(tables: pd.DataFrame, allowances: pd.DataFrame, summaries: pd.DataFrame):
    """Format assertion values only after all calculated labels exist."""
    rows = []
    for row in summaries.itertuples():
        rows.append({"figure": "redistribution", "panel": "a", "case": row.case, "item": "moved",
                     "label": f"Moved: {row.moved_pct:.0f} %", "displayed": True})
    for row in tables.itertuples():
        rows.append({"figure": "redistribution", "panel": row.panel, "case": row.case, "item": row.item,
                     "label": _pct(row.pct), "displayed": True})
    for row in allowances.itertuples():
        if row.panel == "a":
            district = int(row.district)
            without_power = str(row.without_power).lower() == "true"
            label = None if without_power else (f"D{district}\n{row.allowance_pct:.0f} %" if np.isfinite(row.allowance_pct) else f"D{district}\nnone")
            item = f"D{district}"
        else:
            without_power = False
            label = "none" if not np.isfinite(row.allowance_pct) else f"{row.allowance_pct:.0f} %"
            item = row.soc
        rows.append({"figure": "charging_allowance", "panel": row.panel, "case": row.case, "item": item,
                     "label": label, "displayed": not without_power})
    return pd.DataFrame(rows)


def analyse(input_root: Path, output: Path, check_reference: bool = True, reference_root: Path | None = None) -> dict:
    """Write the D4 12/24/48/120-hour action values to a new directory.

    Redistribution is recomputed from full original intention records. Allowances
    use original extracted agent means/counts, with the original CSV boundary
    before map/table arithmetic. Expected files are late-read assertions only.
    """
    guard_output(output,input_root)
    input_root, output = Path(input_root).resolve(), Path(output).resolve()
    if output == input_root or input_root in output.parents:
        raise ValueError("Choose an output directory outside the read-only input edition.")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {output}")
    manifest_path = input_root / "actions" / "cases.json"
    manifest = json.loads(manifest_path.read_text())
    cases = manifest["cases"]
    if [c["case"] for c in cases] != CASES or manifest["root_seed"] != 42 or manifest["arm"] != "FULL":
        raise ValueError("This analysis requires the four original D4 full-system, root42 cases in their original order.")
    input_hashes = {"actions/cases.json": _sha256(manifest_path)}
    frames, allowances, windows = [], [], []
    for case in cases:
        run = _inside(input_root, case["run_dir"])
        summary_path = _inside(input_root, case["summary"])
        intentions = _inside(input_root, case["intention_csv"])
        if intentions != run / "recovery_public_intentions.csv":
            raise ValueError("The case’s intention CSV must belong to its declared portable run folder.")
        summary = json.loads(summary_path.read_text())
        timing = summary["timing"]
        if summary["case"] != case["case"] or summary["key"] != case["key"]:
            raise ValueError("Case and original extract identities do not match.")
        if timing["onset_h"] != case["onset_h"] or timing["restoration_h"] != case["restoration_h"]:
            raise ValueError("Case and original extract observation windows do not match.")
        original.bind_inputs(run, case["key"], summary, case["onset_h"], case["restoration_h"])
        frames.append(original.flows(case["case"]))
        allowances.extend(original.allowance(case["case"]))
        for path in (summary_path, intentions):
            input_hashes[str(path.relative_to(input_root))] = _sha256(path)
        windows.append({k: case[k] for k in ("case", "key", "onset_h", "restoration_h", "run_end_h", "days")})
    # The original prep writes these CSVs; the original map builder reads them.
    flow_values = _csv_stage(pd.concat(frames, ignore_index=True))
    allowance_values = _csv_stage(pd.DataFrame(allowances))
    original.bind_summaries(flow_values, allowance_values)
    edges, tables, maps, summaries, labels = _map_values()
    result = {"schema": "evcar-reported-actions-v1", "stage": "full original intentions and retained measured agent summaries to plotted action values",
              "case_count": len(cases), "windows": windows, "input_sha256": input_hashes,
              "flow_rows": len(flow_values), "allowance_rows": len(allowance_values), "edge_rows": len(edges),
              "moved_table_rows": len(tables), "allowance_map_rows": len(maps), "label_rows": len(labels),
              "displayed_labels": int(labels.displayed.sum()), "reference_checked": bool(check_reference)}

    # No expected observation, plotted value or label is read until calculation ends.
    if check_reference:
        reference_base = Path(reference_root).expanduser().resolve() if reference_root is not None else input_root
        expected = reference_base / "expected" / "actions"
        expected_flows = pd.read_csv(expected / "flows_c06i_185.csv")
        expected_allowances = pd.read_csv(expected / "allowance_c06i_185.csv")
        expected_edges = pd.read_csv(expected / "fig_numbers_P3_FIGURE4_RA_MAP_C06IT_v7.csv")
        expected_tables = pd.read_csv(expected / "fig_numbers_P3_FIGURE4_RA_MAP_C06IT_v7_table.csv")
        expected_maps = pd.read_csv(expected / "fig_numbers_P3_FIGURE5_DCA_MAP_C06IT_v7.csv")
        for frame in (expected_flows, expected_allowances, expected_edges, expected_tables, expected_maps):
            frame.drop(frame.index[~frame.case.isin(CASES)], inplace=True)
            frame.reset_index(drop=True, inplace=True)
        # Only run_folder is noncomputational path metadata and is ignored.
        pd.testing.assert_frame_equal(flow_values.drop(columns=["run_folder"]), expected_flows.drop(columns=["run_folder"]), check_exact=True)
        pd.testing.assert_frame_equal(allowance_values, expected_allowances, check_exact=True)
        # Original figure values pass through their CSV export before comparison.
        pd.testing.assert_frame_equal(_csv_stage(edges), expected_edges, check_exact=True)
        pd.testing.assert_frame_equal(_csv_stage(tables), expected_tables, check_exact=True)
        pd.testing.assert_frame_equal(_csv_stage(maps), expected_maps, check_exact=True)
        # Moved title derives from the independently recalculated global flow share.
        expected_label_values = _expected_labels(expected_tables, expected_maps, summaries)
        pd.testing.assert_frame_equal(labels, expected_label_values, check_exact=True)
        result["reference_checks"] = {"all_flow_values_exact_except_run_folder": True, "all_allowance_values_exact": True,
                                      "all_plotted_edges_exact": True, "all_moved_table_cells_exact": True,
                                      "all_district_and_soc_map_cells_exact": True, "all_display_labels_exact": True,
                                      "original_csv_preparation_stage_preserved": True}
        result["expected_sha256"] = {p.name: _sha256(p) for p in expected.glob("*.csv")}
        result["all_checks_pass"] = True
    output.mkdir(parents=True, exist_ok=True)
    for name, frame in (("flows", flow_values), ("allowances", allowance_values), ("edges", edges),
                        ("moved_tables", tables), ("allowance_maps", maps), ("flow_summary", summaries), ("labels", labels)):
        frame.to_csv(output / f"actions_{name}.csv", index=False)
    (output / "actions_summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result
