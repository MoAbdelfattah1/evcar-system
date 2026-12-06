"""The EVCAR study NSGA-II calibration package (folder 113, 22 Oct 2026): shared definitions.

Agreed design: sections 137 to 155 (authorised in section 155). Standard library plus numpy.
Nothing here starts a simulation.

Contents
  parameters      load the parameter file (configs/calibration_parameters_default.json) with every undecided value
  genes           the 13 policy genes in [0, 1] and their decoder into the nsga2_offline_v3 policy file
  cases           the outage cases (training D3 24 h and D5 24 h, validation D4 24 h, holdout D6 48 h)
  configs         run configurations from the folder 111 templates (same switches as the production launcher)
  hashes          engine source tree hash (same method as folders 111 and V16 to V19D), file and JSON hashes
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent.parent
PARAMETERS_DEFAULT = PACKAGE / "configs" / "calibration_parameters_default.json"
TEMPLATES = {
    "NORMAL": PACKAGE / "templates" / "TEMPLATE_NORMAL_from107_N0.json",
    "NO_EVCAR": PACKAGE / "templates" / "TEMPLATE_NO_EVCAR_from107_N1.json",
    "CONTROLLER": PACKAGE / "templates" / "TEMPLATE_CONTROLLER_from108_C1.json",
}
THRESHOLDS_DEFAULT = PACKAGE / "inputs" / "controller_thresholds_WG_CORRECTED_seed42.json"
PROVISIONAL_LINES_NAME = "configs/evcar_v19/normal_lines_PROVISIONAL_V16_5roots_v19d_fold.json"  # inside the engine
NSGA_CONTROLLER = "nsga2_offline_v3"
HOOK_VERSION = "evcar_nsga_hook_v1"
SOC_CLASSES = ("critical", "low", "medium", "high")
LEVELS = ("near_normal", "moderate", "heavy")

# ------------------------------------------------------------------------------------------------ cases
# key: (outage districts, outage duration h, simulated days). Onset: template outage.injection_day 3 at 12:00, i.e.
# absolute hour 60 after the 2 warm up days (the same for every case); run end 9 x 24 = 216 h.
CASES = {
    "D3_H024": ([3], 24.0, 9),
    "D5_H024": ([5], 24.0, 9),
    "D4_H024": ([4], 24.0, 9),
    "D6_H048": ([6], 48.0, 9),
    "D4_H012": ([4], 12.0, 9),
    "D4_H048": ([4], 48.0, 9),
    "D6_H024": ([6], 24.0, 9),
    "D4D6_H024": ([4, 6], 24.0, 9),
    "D3D4D5_H024": ([3, 4, 5], 24.0, 9),
}


def case_timing(case: str, template: dict | None = None) -> dict:
    """Onset, restoration and run end (absolute hours) of a case, read from the controller template's outage block."""
    districts, duration, days = CASES[case]
    tpl = template or load_template("CONTROLLER")
    o = tpl["outage"]
    onset = 24.0 * (int(o["injection_day"]) - 1) + float(o["outage_start_hour"])
    end = 24.0 * days
    restoration = onset + duration
    return {"case": case, "districts": districts, "duration_h": duration, "days": days, "onset_h": onset,
            "restoration_h": restoration, "run_end_h": end,
            # recovery value of a run that is not recovered (or not confirmed) within the run: run end + 24 h,
            # expressed like the recovery time, in hours after power back
            "censored_recovery_h": end + 24.0 - restoration}


# ------------------------------------------------------------------------------------------------ hashes
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def sha256_json(value) -> str:
    return hashlib.sha256(canonical(value)).hexdigest()


def engine_tree_sha256(engine: Path) -> tuple[str, int]:
    """Engine source tree hash used since V16 (folder 111 evcar_prod_common.engine_tree_sha256): every src/**/*.py, path
    relative to src + NUL + bytes + NUL, sorted by path."""
    src = Path(engine) / "src"
    files = sorted((p for p in src.rglob("*.py") if "__pycache__" not in p.parts),
                   key=lambda p: p.relative_to(src).as_posix())
    if not files:
        raise SystemExit(f"no engine sources under {src}")
    h = hashlib.sha256()
    for p in files:
        h.update(p.relative_to(src).as_posix().encode() + b"\0" + p.read_bytes() + b"\0")
    return h.hexdigest(), len(files)


def write_json(path: Path, data) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(data, indent=1, sort_keys=False, default=_json_default) + "\n")
    tmp.replace(path)
    return sha256_file(path)


def _json_default(x):
    try:
        import numpy as np
        if isinstance(x, np.generic):
            return x.item()
    except Exception:
        pass
    raise TypeError(f"not JSON serialisable: {type(x)}")


def read_json(path: Path):
    return json.loads(Path(path).read_text())


# ------------------------------------------------------------------------------------------------ parameters
def load_parameters(path: Path | None = None) -> dict:
    p = Path(path) if path else PARAMETERS_DEFAULT
    params = read_json(p)
    if params.get("schema") != "evcar_nsga_calibration_parameters_v1":
        raise SystemExit(f"{p}: not a evcar_nsga parameter file")
    params["_path"] = str(p.resolve())
    params["_sha256"] = sha256_file(p)
    return params


def n_genes() -> int:
    return len(GENES)


def mutation_probability(params: dict) -> float:
    v = params["operators"].get("mutation_probability")
    return 1.0 / n_genes() if v in (None, "1/n_genes") else float(v)


# ------------------------------------------------------------------------------------------------ genes
# (index, name, role, decoded range or rule). Every gene lies in [0, 1].
GENES = (
    ("a_near_critical", "allowance", "near normal district, critical SoC class (< 20 %)"),
    ("a_near_low", "allowance", "near normal district, low SoC class (20 to 40 %)"),
    ("a_near_medium", "allowance", "near normal district, medium SoC class (40 to 70 %)"),
    ("a_near_high", "allowance", "near normal district, high SoC class (>= 70 %)"),
    ("a_stressed_critical", "allowance", "stressed district (moderate or heavy), critical SoC class"),
    ("a_stressed_low", "allowance", "stressed district, low SoC class"),
    ("a_stressed_medium", "allowance", "stressed district, medium SoC class"),
    ("a_stressed_high", "allowance", "stressed district, high SoC class"),
    ("open_near_normal", "opening", "admission level of a near normal district (score <= b1)"),
    ("open_moderate", "opening", "admission level of a moderately stressed district (b1 < score <= b2)"),
    ("open_heavy", "opening", "admission level of a heavily stressed district (score > b2)"),
    ("b1_near_moderate", "boundary", "stress boundary between near normal and moderately stressed"),
    ("b2_moderate_heavy", "boundary", "stress boundary between moderately and heavily stressed (share of b1..max)"),
)


def _level(g: float, lo: float, hi: float, step: float) -> float:
    """Gene g in [0, 1] to the grid lo, lo + step, ... hi, each grid value with the same share of [0, 1]."""
    n = int(round((hi - lo) / step)) + 1
    k = min(n - 1, int(math.floor(float(g) * n)))
    return round(lo + k * step, 10)


def _round_to(x: float, res: float) -> float:
    return round(round(float(x) / res) * res, 10)


def decode(genes, params: dict) -> dict:
    """The 13 genes to the policy content. Rules (parameter file, block 'decode'):
    allowances on the 10 % grid inside the umbrella floors (critical >= 0.8, low >= 0.5, medium and high >= 0.1),
    made non increasing with the SoC class (critical >= low >= medium >= high; 'cummin' keeps each gene's meaning,
    'sort' sorts the four values); openings on the 10 % grid in [opening_min, 1], made non increasing with the stress
    level when opening_monotone is true (agreed meaning: a stressed district gets a smaller opening); boundaries
    b1 = B x g11 and b2 = b1 + (B - b1) x g12 on a 0.01 grid, B = stress_boundary_max."""
    g = [float(x) for x in genes]
    if len(g) != n_genes() or not all(0.0 <= x <= 1.0 and math.isfinite(x) for x in g):
        raise ValueError(f"genes must be {n_genes()} values in [0, 1]")
    d = params["decode"]
    step = float(d["allowance_step"])
    floors = [float(d["allowance_floors"][c]) for c in SOC_CLASSES]

    def vector(start):
        v = [_level(g[start + i], floors[i], 1.0, step) for i in range(4)]
        if d["allowance_monotone"] == "cummin":
            for i in range(1, 4):
                v[i] = min(v[i], v[i - 1])
        elif d["allowance_monotone"] == "sort":
            v = sorted(v, reverse=True)
            v = [max(v[i], floors[i]) for i in range(4)]
            v = sorted(v, reverse=True)
        else:
            raise ValueError("decode.allowance_monotone must be 'cummin' or 'sort'")
        return [round(x, 10) for x in v]

    near, stressed = vector(0), vector(4)
    omin = float(d["opening_min"])
    o = [_level(g[8 + i], omin, 1.0, float(d["opening_step"])) for i in range(3)]
    if d["opening_monotone"]:
        o[1] = min(o[1], o[0])
        o[2] = min(o[2], o[1])
    B = float(d["stress_boundary_max"])
    res = float(d["stress_boundary_resolution"])
    b1 = _round_to(B * g[11], res)
    b2 = _round_to(b1 + (B - b1) * g[12], res)
    b2 = max(b1, min(B, b2))
    measure = str(d.get("stress_measure", "relative"))
    if measure not in ("envelope", "relative"):
        raise ValueError("decode.stress_measure must be 'envelope' or 'relative'")
    return {"alpha_near_normal": near, "alpha_stressed": stressed,
            "openings_by_stress_level": dict(zip(LEVELS, o)), "stress_boundaries": [b1, b2],
            "stress_measure": measure}


def phenotype_hash(decoded: dict) -> str:
    return sha256_json(decoded)


def policy_file(decoded: dict, *, policy_id: str, provenance: dict) -> dict:
    """The policy file read by nsga2_offline_v3 (engine hook evcar_nsga_hook_v1). The RA weights are uniform (1.0): the
    RA does not use the controller's district draw (FACTS section 4); alpha_outage is a copy of the stressed
    vector and is never used (a dark district cannot serve; FACTS section 1.7)."""
    weights = {c: [1.0] * 6 for c in SOC_CLASSES}
    return {
        "schema": "evcar_nsga_policy_v1",
        "policy_id": policy_id,
        "acceptance_status": "calibration_candidate_unvalidated",
        "phenotype_sha256": phenotype_hash(decoded),
        "decoded": decoded,
        "provenance": provenance,
        "knee": {
            "alpha_normal": decoded["alpha_near_normal"],
            "alpha_stressed": decoded["alpha_stressed"],
            "alpha_outage": decoded["alpha_stressed"],
            "district_weights_by_soc_class": weights,
            "evcar_nsga": {"hook_version": HOOK_VERSION, "stress_boundaries": decoded["stress_boundaries"],
                       "openings_by_stress_level": decoded["openings_by_stress_level"],
                       "stress_measure": decoded.get("stress_measure", "envelope")},
        },
    }


# ------------------------------------------------------------------------------------------------ configs
# The production launcher's V19C and V19D switches (folder 111 evcar_prod_common), set explicitly in every config.
V19C_SWITCHES = {
    "long_redirect_buffer": {"enabled": False},
    "hold_ra_sent": {"enabled": False},
    "gradual_release": {"enabled": True, "step_h": 6.0, "factors": [0.6, 0.4, 0.2]},
    "reliability_on_arrival": {"enabled": True},
    "district_uf_limit": {"enabled": True, "factor": 1.2},
    "energy_guard_floors": {"enabled": True},
}


def v19d_switches(openings: bool, auction_fix: bool = True) -> dict:
    return {"method_openings": {"enabled": bool(openings), "u1_exempt": True, "rh_soc_class": "medium"},
            "auction_da_no_market_cap": {"enabled": bool(auction_fix)}}


def load_template(kind: str) -> dict:
    return read_json(TEMPLATES[kind])


def materialise(*, kind: str, case: str | None, root: int, run_name: str, results_dir: Path, lines: Path,
                thresholds: Path, policy_path: Path | None = None, switches: dict | None = None,
                extra_evcar_v19: dict | None = None, provenance: dict | None = None) -> dict:
    """One run configuration. kind NORMAL (9 days, no outage), NO_EVCAR (case) or NSGA (case, policy file).
    Changed against the folder 111 templates: scenario_id, location_key, mode, results_dir, seed, num_days, outage,
    thresholds path, normal lines path, the V19C and V19D switches, and for NSGA the controller and policy keys."""
    tkind = {"NORMAL": "NORMAL", "NO_EVCAR": "NO_EVCAR", "NSGA": "CONTROLLER"}[kind]
    cfg = copy.deepcopy(load_template(tkind))
    cfg["scenario_id"] = run_name
    cfg["location_key"] = run_name
    cfg["mode"] = run_name
    cfg["results_dir"] = str(Path(results_dir))
    cfg["seed"] = int(root)
    if isinstance(cfg.get("campaign"), dict):
        cfg["campaign"]["seed"] = int(root)
    days = 9 if case is None else CASES[case][2]
    cfg["simulation"]["num_days"] = int(days)
    if kind != "NORMAL":
        districts, duration, _ = CASES[case]
        cfg["outage"]["enabled"] = True
        cfg["outage"]["outage_districts"] = [int(x) for x in districts]
        cfg["outage"]["outage_duration_h"] = float(duration)
    if "per_district_thresholds_path" in cfg.get("evcar", {}):
        cfg["evcar"]["per_district_thresholds_path"] = str(thresholds)
    p3 = cfg.setdefault("evcar_v19", {})
    p3["enabled"] = True
    p3.setdefault("recovery", {})["normal_lines_path"] = str(lines)
    sw = switches or {}
    p3["v19c"] = copy.deepcopy(sw.get("v19c", V19C_SWITCHES))
    p3["v19d"] = copy.deepcopy(sw.get("v19d", v19d_switches(openings=(kind == "NSGA"), auction_fix=(kind == "NSGA"))))
    for part in ("ra", "layer1", "da"):
        p3.pop(part, None)
    for k, v in (extra_evcar_v19 or {}).items():  # e.g. the V19E switches (parameter evcar_v19_extra_switches)
        if not str(k).startswith("_"):
            p3[k] = copy.deepcopy(v)
    if kind == "NSGA":
        ev = cfg["evcar"]
        ev["enabled"] = True
        ev["controller_id"] = NSGA_CONTROLLER
        ev["redistribution_control"]["enabled"] = True
        ev["service_control"]["enabled"] = True
        ev["nsga2_policy_path"] = str(policy_path)
        ev["nsga2_allow_unvalidated_policy"] = True
    cfg.setdefault("run_provenance", {})["evcar_nsga2_calibration_113"] = provenance or {}
    return cfg
