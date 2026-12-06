# Recalculating all EVCAR paper results

The `full-paper` command recalculates the paper results from the measurements saved from the simulation runs: the full comparison across outage locations and durations, the final recovery system table, the calibration history and the agent actions. It draws basic plots of these values in the default Matplotlib style; the code that draws the paper's figures is not part of this release. It starts no vehicle simulation or optimiser search.

## Install and run

Use Python 3.11. Create a virtual environment and install the source folder with the package versions fixed in `OBSERVED_ANALYSIS_CONSTRAINTS.txt`:

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install --constraint OBSERVED_ANALYSIS_CONSTRAINTS.txt .
```

For the wheel, keep the supplied `OBSERVED_ANALYSIS_CONSTRAINTS.txt` beside it and use the same environment:

```sh
python -m pip install --constraint OBSERVED_ANALYSIS_CONSTRAINTS.txt './evcar_recovery-1.0.0-py3-none-any.whl'
```

The constraints fix the versions of the scientific packages that the command uses. The check of the installed command used these package versions, which were already installed. A separate check on 28 November 2026 installed the source with these constraints into a new Python 3.11.7 virtual environment on macOS, and the tests passed; the release makes no claim for installation on other platforms. The byte comparisons of `--check-reference` expect these package versions.

The command needs no Tectonic, Poppler, PyMuPDF or fonts; the software does not download scientific inputs and does not change the `HOME` environment variable.

Extract the six district case dataset. It unpacks into the common folder `evcn_case_data/`; the saved EVCAR measurements are in `evcn_case_data/simulation_results/evcar/`. The command reads only `numeric_inputs/` there; it does not need the Sioux Falls display tables, which only the original figure scripts read. The software archive contains no CSV file derived from the Sioux Falls provider data, neither the original nor a recreated one.

Run:

```sh
evcar full-paper --data-root /path/to/evcn_case_data/simulation_results/evcar --output /path/to/new_results --check-reference
```

`evcar-full-paper` runs the same command directly. The output folder must be new and lie outside the input and software folders. Every input must match its stored hash; no option accepts changed inputs. The option `--input-profile source-acquired-tntp-v1`, which selects display tables prepared from newly downloaded Sioux Falls files, is still accepted; it concerns only the display tables of the original figure scripts and therefore changes no input that this command reads.

## Data and calculation stages

The EVCAR folder of the dataset contains `numeric_inputs/` and `artwork_observations/`; this command reads only `numeric_inputs/`. `CODE_DATA_SPLIT.json`, under `src/evcar_recovery/_full_paper/` in the source distribution, classifies and hashes the files the command reads and the independent reference values for the checks.

The command first runs the existing reported analysis in full (`evcar_recovery.reported_results all`), which recalculates the comparison, calibration history and agent action values. It calculates the Pareto front anew from the full search archive; no earlier result table supplies these values. It then copies the Table 3 TeX written by this calculation to `Table3_recalculated.tex` and draws basic plots of the duration values, the Pareto front and the agent actions.

The per condition measurements that the command starts from are intermediate results saved from the original simulation runs. This route does not rerun the full set of simulation runs behind them or the 2,100 optimiser evaluations. The separate example commands run matched individual simulation cases; a single example is not the paper's whole comparison across durations and locations.

## Outputs and checks

The output includes `numeric/`, `Table3_recalculated.tex`, basic plots under `plain_plots/`, and calculation logs. `ANALYSIS_REPORT.json` describes the finished calculation. With `--check-reference`, the command compares the results with independently stored reference values only after all calculation steps finish and writes the comparison to `REFERENCE_VERIFICATION.json`. All checks are numerical.

The checked run reproduced the 678 row per condition table, the 66 row and 198 row aggregate collections, all 44 duration curve points, the calibration's Pareto front and the values of policy c06, which the paper uses, and the agent action values for all four durations. The final Table 3 TeX is byte identical. The 3,240 time series rows of the paper's Figure 5 were written by the original figure script and are not recalculated in this release.

## Source distribution and wheel

The source ZIP contains the unchanged results dashboard and the full software source. The wheel installs the command line software, the calculation modules of `full-paper` and the independent reference values for the checks. It does not install the HTML dashboard. The saved measurements come only with the separate case dataset; neither software distribution contains them.

Scientific inputs and external sources keep their separately documented terms.
