# Recalculating the paper comparisons and calibration history

The five examples run the original 3,500 EV case and calculate the results of the four 24 hour outage cases in D4. The commands below calculate the final comparisons across outage durations, the table across outage locations, the calibration history values and the agent action results for four outage durations. Their inputs are measurements saved from the simulation runs and supplied separately; they are not population or network inputs.

Use the checked Python environment with the installed package. Choose an output folder outside the supplied measurements; the command never overwrites existing folders. With the public six district dataset, use its portable measurements, from which machine specific paths have been removed:

```sh
python -m evcar_recovery.reported_results all --analysis-inputs evcn_case_data/simulation_results/evcar/numeric_inputs --input-profile portable-v1 --output ./reported-results
```

The public dataset does not contain the reference values that `--check-reference` reads from the analysis inputs. `evcar full-paper --check-reference` compares the same values with the reference values installed with the software.

By default, the command expects the original inputs with their original hashes. A separately prepared copy in which three files differ from the originals only by the removal of machine specific path information must be chosen explicitly:

```sh
python -m evcar_recovery.reported_results all --analysis-inputs /path/to/portable-recorded-analysis --input-profile portable-v1 --output ./portable-reported-results --check-reference
```

The `portable-v1` profile accepts only its versioned descriptor and the 27 files bound to it by hash. Twenty-four files keep their original hashes; the other three are the documented copies in which only path information has been normalised. This option does not extend compatibility with original simulation outputs and changes no numerical helper, the chosen policy or any reference value.

The `comparison`, `calibration` and `actions` parts can also be run separately. The command checks the hashes of the scientific inputs before calculating. It opens the optional reference values only after calculation, so they do not supply the answers.

## Original comparison calculations

`comparison` reads the original per condition measurements and the recovery measurements used in the paper. It recreates the original intermediate tables, the 44 values of the duration figure and all 48 data cells of the final four column comparison table. Outputs include `data/`, `duration_figure_values.csv` and the full `results_table.tex` fragment.

The table keeps the original rules for the choice of locations, threshold eligibility, signed changes, the treatment of runs that have not recovered when the simulation ends, averaging, half up rounding, dashes and bold entries. The duration figure has its own original eligibility rule. Its three hour recovery point uses the mean over all six location changes; this differs from the table value, which follows the threshold eligibility rule. These rules are kept separate.

## Calibration history and policy c06

`calibration` reads the saved results of the original 2,100 candidate slots: five NSGA-II search streams and two random search streams, each with 300 candidate slots. Candidate slots, distinct decoded policies and case simulations are different counts. The original archive holds the results of both training outages for each candidate.

The command calculates the Pareto membership, the plotted points, the original parallel axis coordinates, the auxiliary reference checks on the training outages and the thirteen parameters of the chosen policy. The chosen policy is c06, `nsga_s20261102_g014_c06`. The paper did not use the automatic knee point, which is stored separately. The five auxiliary controller reference checks were not drawn as additional comparisons in the final figure. The fixed policy supplied to the runtime stays unchanged. This command analyses the saved search history; it does not launch optimisation or repeat the candidate simulations.

## Action results

`actions` uses the original records of charging intentions and the decision summaries for D4 outages lasting 12, 24, 48 and 120 hours. It keeps the original time windows, filters for destinations with power, event counting, allowance aggregation and display labels. Outputs include flow counts, edge shares, tables of moved intentions, allowances by district and state of charge and the values shown in the two final action figures. The original whole number counts of intentions and decisions are not rescaled.

## Starting from original simulation outputs

The optional route from original simulation outputs takes an explicit JSON map of the paper's cases and their normal references:

```sh
python -m evcar_recovery.reported_results all --analysis-inputs /path/to/recorded-analysis/release --native-results-map /path/to/native-aliases.json --output ./from-native-results --check-reference
```

The map identifies cases by their stored identifiers, not by guessing from folder names. It names the original result folders and three distinct normal runs: the reference used by the nine day cases, the separate reference used by the fourteen day cases and the twenty-one day reference. The two fourteen day normal runs are not interchangeable. Before collecting any values, the command checks the stored identities (identifiers and SHA256 hashes) of the required source, configuration, input and record files. If a required record cannot be confirmed, this route stops.

The collected values pass through the original measurement and recovery functions and then through the same comparison and action calculations. On this route, `comparison` and `all` also calculate the time series of the four 24 hour D4 cases and, after calculation, check them against the original exports for the paper. The report states which measurements came from the supplied simulation outputs and which measurements of unrelated reference controllers still come from the saved inputs. Calculating from existing simulation outputs is not the same as a new set of simulation runs. The fresh runs of the five original examples remain the limited check that replays the simulation; this command does not itself start vehicle simulations.

The registry of original outputs and the alias template, supplied with the saved measurements, list the cases and the source code and configuration bound to each. The software provenance identifies the original source stages. When you produce compatible outputs, keep the full event and recovery records. The D4 example command and its strict check stay unchanged.

## Scope and records

Each analysis writes the input hashes, details of each calculation stage and the results of any optional checks after calculation. The route from saved measurements recreates the reported analysis from the original measurements saved from the simulation runs. The route from simulation outputs also confirms the step from the matching original outputs to these measurements. Calibration remains an analysis of the saved search archive in both routes. Neither route establishes empirical validation, new calibration, transfer to other networks or completion of a set of simulation runs that has not been run.

The package contains no raw outputs of the fleet set of simulation runs and no full network or population dataset. Code, case inputs for the runtime, saved measurements and publication identifiers are separate research objects.

## Source code of the original calibration search

The source archive includes `advanced/original_calibration/`: the original search code, unchanged byte for byte, the manifests written by the search runs, the records of the finished search streams and a plan reconstructed from those records that runs nothing (a dry plan). The seven Python files of the search match the files that produced the search records. This research copy is separate from the installed analysis commands. Because it keeps its original paths and dependencies, any future search needs an explicitly prepared workspace; the commands above start no search. The parameter file that produced the search is identified separately from the general package defaults.
