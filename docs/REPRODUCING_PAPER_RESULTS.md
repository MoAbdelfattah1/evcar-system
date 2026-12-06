# Calculating the paper results from a simulation run

The package includes the original paper calculations for the reduced 3,500 EV, seed 42 example: a 24 hour outage in D4 beginning at simulation hour 60. The outage run lasts nine days; its matching normal reference lasts fourteen days. The analysis reads finished results and writes to a separate folder.

After installing the package, run:

```bash
python -m evcar_recovery.paper_metrics --result /path/to/outage-result --normal /path/to/normal-result --output /path/to/new-analysis
```

`--result` and `--normal` name the directories containing `config_snapshot.json` and the event/indicator CSV files. They are the result directories inside the run workspaces. The four outage examples (Without EVCAR, Redistribution Agent only, District Charging Agents only and both agents together) use the same command with their matching normal reference. The normal example provides the reference rather than an estimate of outage impact.

For the example with both agents together, add the optional reference check:

```bash
python -m evcar_recovery.paper_metrics --result /path/to/both-result --normal /path/to/normal-result --output /path/to/new-both-check --check-selected-example
```

The command checks the expected values only after calculation. They do not enter the model, indicator formulas or curve construction. For this example, the checks cover the full curve values, allowance aggregation and system recovery, alongside the per run indicators.

## What is calculated

- Utilisation increase uses the original matched normal values by day type and time bin, the 0.05 denominator floor, the worst receiving district and the six hour centred median. The indicator is the peak of that curve.
- Connection reliability uses the original Erlang-B quantity: the lowest receiving district value during the outage minus the matching normal median. The plotted curve keeps the original three hour centred mean used for display.
- Public waiting uses queue minutes from public charging events; rerouting drive is excluded. The per run indicator is the outage window P95 minus the matching normal P95. The plotted curve is the original four hour moving P95, with its normal reference written as `wait_normal` in the curve table.
- Action summaries keep the original filters on decision rows, the counts of public charging intentions by origin and final district and the mean allowances by district and state of charge class. They cover the outage and the first 24 hours after restoration.
- Return to normal uses the paper’s original final system recovery criteria, original reference windows and confirmation rule. The three examples with EVCAR use the original margins; the example without EVCAR uses the original strict criteria. The engine’s strict recovery record is reported separately.

The receiving districts for this example are D2, D3, D5 and D6. The included recovery reference files are the unchanged fixed inputs of the original calculation, and the command reads them without modification. Only the input and output paths have been made portable. The package does not run the original build scripts or import files from outside the package.

## Outputs and scope

The new directory contains `indicators.json`, `plotted_curves.csv`, action/allowance tables, the reconstructed recovery windows, `recovery_result.json` and `analysis_manifest.json`. The manifest lists the input and reference hashes and the results of the optional checks. The curves keep their full original calculation range and mark the part shown in the original example figure, from −2 to 72 hours. The supplied table formatting keeps the original half up rounding.

These are results for a single run. The paper’s comparison table also combines the original outage locations with its threshold and averaging rules, so one D4 run does not give the mean printed there. This workflow checks the D4 example with both agents; it does not claim that every duration, controller, location or table mean has been freshly rerun.

The analysis needs the full raw records: the configuration, aggregated indicators, charging events, recovery actions and public intentions, the recovery activation manifest and the observations of each closed time bin. It also needs the original input configuration to reconstruct the recovery calendar. Keep the raw results and the analysis folder separate. The command never overwrites existing inputs or outputs.
