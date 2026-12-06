<picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/evcar-banner-dark.svg"><img alt="EVCAR" src="docs/assets/evcar-banner-light.svg" width="100%"></picture>

# <picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/evcar-symbol-dark.svg"><img alt="" src="docs/assets/evcar-symbol-light.svg" width="40" height="40" align="absmiddle"></picture> EVCAR

[![Licence: GPL-3.0-or-later](https://img.shields.io/badge/licence-GPL--3.0--or--later-blue.svg)](LICENSE)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](pyproject.toml)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24664740-blue.svg)](https://doi.org/10.5281/zenodo.24664740)
[![ORCID](https://img.shields.io/badge/ORCID-0009--0007--9188--9923-A6CE39.svg)](https://orcid.org/0009-0007-9188-9923)

EVCAR is a recovery system for electric vehicle charging networks during and after a power outage. It runs inside EVCN-Simulator with two kinds of agents: a Redistribution Agent, which directs public charging requests to districts with power and free chargers, and District Charging Agents, which set how much energy each EV may charge so that more drivers are served.

This repository contains the EVCAR source code with the EVCN-Simulator engine it runs on, a results dashboard that runs offline in a web browser, the paper examples and the commands that recalculate the paper results. EVCAR version 1.0.0 is archived on Zenodo at https://doi.org/10.5281/zenodo.24664740. It runs on EVCN-Simulator version 1.0.0 (https://doi.org/10.5281/zenodo.24664738); please cite the simulator as well (see [Citation](#citation)).

Start with the paper examples. Four examples use a 24 hour power outage in the residential district D4: without EVCAR, with the Redistribution Agent only, with the District Charging Agents only and with both agents together. A fifth example provides the normal operation reference without an outage. All five use the same case with 3,500 EVs; the input data are supplied separately.

## Contents

- [What EVCAR does](#what-evcar-does)
- [System architecture](#system-architecture)
- [Recovery modes](#recovery-modes)
- [Paper examples](#paper-examples)
- [Dashboard](#dashboard)
- [Repository layout](#repository-layout)
- [Quickstart](#quickstart)
- [Reproducing the paper results](#reproducing-the-paper-results)
- [Your own inputs](#your-own-inputs)
- [Citation](#citation)
- [Licence](#licence)

## What EVCAR does

The Redistribution Agent observes the charging network: free capacity, approaching vehicles, queues, charging service, utilisation, electrical loading, voltage deviation and power status. For each EV that requests charging, it decides which chargers to offer after checks of power, range, capacity reserve and priority, and the driver then chooses among them with the original driver choice rule. Each District Charging Agent responds to the conditions in its own district and to the requesting EV, and sets the fraction of the ordinary requested top up that the EV may charge, by battery class.

The agents apply a policy of thirteen settings: four charging allowances for near normal conditions, four for stressed conditions, three redistribution capacity fractions and two stress thresholds. The settings stay fixed during a run, while the current vehicle and district conditions decide the actions. After power returns, the recovery recommendations also apply information rules: night charging below 20% battery state, a normal top up threshold of 50% and information on free chargers after the period of high demand. The calibration searched for these settings with the nondominated sorting genetic algorithm II (NSGA-II) on 24 hour outages in the industrial district D3 and the commercial district D5, and ranked the policies by service loss and recovery time.

The standard commands apply the saved policy and run no optimisation. The source ZIP also contains the original offline calibration package in `advanced/original_calibration/`. [The interface](docs/INTERFACE.md) describes the information each agent uses, and [Checks of the public release](VERIFICATION.md) records the checks and their scope.

## System architecture

EVCAR runs as a recovery layer inside the EVCN-Simulator engine:

```text
example settings (both, redistribution, charging, without-evcar, normal)
      |
      v
prepare: separate work folder from the shared runtime and the recovery overlays
         (126 runtime files and 40 input files checked against their stored hashes)
      |
      v
validate: settings checked without simulating
      |
      v
run: EVCN-Simulator carries out travel, queueing, charging, battery updates and electrical operation
      |
      +--> network and vehicle conditions
      |        +--> Redistribution Agent: chargers offered to each requesting EV
      |        +--> District Charging Agents: charging energy allowance by battery class
      |
      +<-- the actions enter the next decisions of the simulation
      |
      v
results --> paper indicators and recovery classification against the matched normal reference
```

[The interface](docs/INTERFACE.md) describes the information each agent uses, and [Recovery limits](docs/RECOVERY_LIMITS.md) gives the rules with which the EVCAR paper classifies recovery.

## Recovery modes

| Example | Mode | Charging recommendations | Session energy |
|---|---|---|---|
| `without-evcar` | Without EVCAR | Ordinary driver choices | Ordinary charging |
| `redistribution` | Redistribution Agent only | Recovery recommendations | Ordinary charging |
| `charging` | District Charging Agents only | Ordinary driver choices | Recovery energy allowance |
| `both` | Both agents together | Recovery recommendations | Recovery energy allowance |

The single agent examples use the settings of the joint policy; they are not separately calibrated. See [Four recovery modes](docs/MODES_AND_POLICY.md).

## Paper examples

| Examples | Outage | Simulated days | Role |
|---|---|---|---|
| `both`, `redistribution`, `charging`, `without-evcar` | 24 hours in the residential district D4 | nine, including two warm up days | the four recovery modes of the EVCAR paper example |
| `normal` | none | fourteen, including two warm up days | the matched normal operation reference, with its own settings and the outage switched off |

All five examples use the reduced six district case with 3,500 EVs and 268 public charging points at 132 stations. They are a sample of the paper's cases, not a full catalogue of its experiments; see [Scope of the examples](docs/REPRODUCTION_STATUS.md).

## Dashboard

Open the [results dashboard](evcar_dashboard/index.html) in a web browser. It shows the EVCAR paper example with both agents, with the Redistribution Agent only and with the District Charging Agents only. It runs offline without installation and starts no simulation. The map shows the district outlines. Its roads come from the Sioux Falls test network, which the software does not include: `python3.11 evcar.py dashboard-map --data-dir evcn_case_data/six_district_recovery` adds the roads, charging stations, homes, workplaces and shops to the map from your own copy of the six district dataset (see `THIRD_PARTY_NOTICES.md`). The [dashboard guide](evcar_dashboard/README.md) explains the curves, the map, the settings and the sources.

The source ZIP includes the dashboard. The installable Python package (wheel) contains the command line software and the analysis files, but not the dashboard.

![The EVCAR results dashboard with both agents during and after the 24 hour outage of district D4](docs/images/evcar-dashboard-both-agents-d4-24h.gif)

The example with both agents, from the start of the 24 hour outage of district D4 at 12:00 on Monday until 72 hours later. The curves show the increase in utilisation factor and the change in connection reliability in districts D2, D3, D5 and D6, compared with the same outage without a recovery system; the map shows where the moved public charging requests go and how much charge each district allows, with the roads, charging stations, homes, workplaces and shops that `evcar dashboard-map` adds from the six district dataset. The page shows one simulation per mode, as the paper does.

## Repository layout

```text
evcar.py                          entry point for a source checkout; the same commands as the installed evcar
src/evcar_recovery/
  cli.py, runtime.py              command interface and preparation of the work folder
  _examples/                      the five paper examples
  _policies/                      the saved recovery policies
  _inputs/                        controller thresholds, normal reference ranges, input checksums
  paper_metrics/                  paper indicators and recovery rules
  full_paper.py, _full_paper/     recalculation of all EVCAR paper results
  _runtime/                       EVCN-Simulator engine and recovery overlays used by EVCAR
advanced/original_calibration/    original offline NSGA-II search package
evcar_dashboard/                  results dashboard; open index.html
docs/                             guides
tests/                            automated checks
VERIFICATION.md, RELEASE_NOTES.md, LICENSE, COPYRIGHT, THIRD_PARTY_NOTICES.md, CITATION.cff, .zenodo.json, SHA256SUMS.txt
CONTRIBUTING.md, CODE_OF_CONDUCT.md, .github/
requirements.txt, requirements-tested.txt, OBSERVED_ANALYSIS_CONSTRAINTS.txt
```

## Quickstart

### Install

EVCAR needs Python 3.11. In the unpacked source folder:

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install .
```

### First commands

These commands need no input data. They list the paper examples and apply the saved recovery policy to two example situations, after checking every file of the included engine against its stored hash:

```sh
evcar examples
evcar policy-example --mode both
```

Without installation, `python3.11 evcar.py` works the same way once the packages in `requirements.txt` are installed; `requirements-tested.txt` lists the package versions used in the checks. The commands download no packages or data. The software contains no input data. The six district dataset (https://doi.org/10.5281/zenodo.24664742) holds the settings and simulation results of the EVCAR paper, and the Supporting Data document (https://doi.org/10.14279/depositonce-27050) explains how the inputs were prepared.

### Run an example

To run the example with both agents:

```sh
python3.11 evcar.py prepare --example both --data-dir /path/to/six-district-data --work-dir ./work/both
python3.11 evcar.py validate --work-dir ./work/both
python3.11 evcar.py run --work-dir ./work/both
```

`prepare` creates a separate work folder, `validate` checks its settings without simulating, and `run` runs the example. Choose a new work folder for each example; existing folders and input data are never overwritten.

Preparation checks 40 input files, including the saved station routing table, and rejects missing or different routing data before an example starts. The run uses the process environment saved with the example, and the execution receipt records it.

Use `--example without-evcar`, `redistribution`, `charging` or `normal` to choose another example. The four outage examples run for nine days and the normal operation reference for fourteen days; each starts with two warm up days.

## Reproducing the paper results

### All paper results

`evcar full-paper --data-root /path/to/evcn_case_data/simulation_results/evcar --output /path/to/new_results --check-reference` recalculates the comparisons, the calibration history and the agent actions of the EVCAR paper from the simulation results in the six district dataset, writes Table 3 and draws simple plots of the values. With `--check-reference` it compares the results with stored reference values. It starts no simulation and no optimisation. To use the package versions of the paper analysis, install with `python -m pip install --constraint OBSERVED_ANALYSIS_CONSTRAINTS.txt .` in Python 3.11. [Recalculating all EVCAR paper results](docs/FULL_PAPER_REPRODUCTION.md) describes the dataset folders, the steps and what the checks cover.

### Results of your own runs

[Calculating the paper results from a simulation run](docs/REPRODUCING_PAPER_RESULTS.md) explains how to calculate the paper indicators, curves and agent decisions from finished runs and their matched normal reference.

### Paper comparisons and calibration history

[Recalculating the paper comparisons and calibration history](docs/REPORTED_ANALYSIS.md) gives the commands for the location and duration comparisons, the calibration history and the action figures for four outage durations, from the saved results or from matching original simulation outputs.

## Your own inputs

Start from the matching example and supply compatible network and population inputs through `--settings`. Such a run is a new experiment with its own assumptions and reference conditions. The policy was calibrated for the six districts of the case. [Inputs and your own network](docs/INPUTS_AND_OWN_NETWORK.md) describes the supported route and its limits.

The software contains no vehicle population, Berlin activity plans or raw simulation outputs. The case inputs, supplied separately, include the saved routing table that the examples need.

## Citation

Please cite the software version you used and EVCN-Simulator version 1.0.0 (https://doi.org/10.5281/zenodo.24664738), on which EVCAR runs. If you use the case data, please also cite the six district dataset and the Supporting Data document. `CITATION.cff` holds the EVCAR citation; GitHub reads it and shows a "Cite this repository" button.

> Abdelfattah, M. (2026). *EVCAR: An Adaptive Recovery System for Electric Vehicle Charging Networks after Power Outages* (Version 1.0.0) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.24664740

> Abdelfattah, M. (2026). *EVCN-Simulator: An Agent Based Simulator for Electric Vehicle Charging Networks under Power Outages* (Version 1.0.0) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.24664738

> Abdelfattah, M. (2026). *Six district electric vehicle charging network: case inputs and simulation results* (Version 1.0) [Data set]. Zenodo. https://doi.org/10.5281/zenodo.24664742

> Abdelfattah, M. (2026). *Electric Vehicle Charging Networks under Power Outages: Supporting Data for Coupled Traffic, Charging and Power Grid Simulation*. DepositOnce. https://doi.org/10.14279/depositonce-27050

```bibtex
@software{abdelfattah_evcar,
  author    = {Abdelfattah, Mohamed},
  title     = {{EVCAR}: An Adaptive Recovery System for Electric Vehicle Charging Networks after Power Outages},
  version   = {1.0.0},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.24664740},
  url       = {https://doi.org/10.5281/zenodo.24664740}
}

@software{abdelfattah_evcn_simulator,
  author    = {Abdelfattah, Mohamed},
  title     = {{EVCN-Simulator}: An Agent Based Simulator for Electric Vehicle Charging Networks under Power Outages},
  version   = {1.0.0},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.24664738},
  url       = {https://doi.org/10.5281/zenodo.24664738}
}

@dataset{abdelfattah_six_district_data,
  author    = {Abdelfattah, Mohamed},
  title     = {Six district electric vehicle charging network: case inputs and simulation results},
  version   = {1.0},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.24664742},
  url       = {https://doi.org/10.5281/zenodo.24664742}
}

@misc{abdelfattah_supporting_data,
  author    = {Abdelfattah, Mohamed},
  title     = {Electric Vehicle Charging Networks under Power Outages: Supporting Data for Coupled Traffic, Charging and Power Grid Simulation},
  year      = {2026},
  publisher = {DepositOnce},
  doi       = {10.14279/depositonce-27050},
  url       = {https://doi.org/10.14279/depositonce-27050}
}
```

### Papers

The methods and results are described in:

- Mohamed Abdelfattah and Timo Hartmann. *A Calibrated Multi Agent Policy for Coordinated Recovery of Urban Electric Vehicle Charging Networks from Large Scale Power Outages*. DepositOnce, 2026. https://doi.org/10.14279/depositonce-27054

## Licence

EVCAR is released under the GNU General Public License version 3 or any later version (GPL-3.0-or-later, see `LICENSE`). Bundled third party components keep their own notices (see `THIRD_PARTY_NOTICES.md`). The licence does not cover input data; the six district dataset states its own terms. See [Licence and attribution](docs/LICENCE_AND_ATTRIBUTION.md).
