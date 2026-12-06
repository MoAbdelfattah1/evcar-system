# Inputs and your own network

The five examples need the separate six district input dataset. Point `--data-dir` to its root; `INPUT_PATH_CONTRACT.json` maps the reduced population, network cache and current source tables used by the examples into a separate working copy. Each example input is checked against its stored hash. The published six district dataset does not contain the population and network inputs; users prepare them following the Supporting Data document. The dataset carries its own licence and source notices, separate from the software licence.

The paper examples, run without `--allow-custom-inputs`, also need the supplied station routing table. Its stored routes keep the same route choice when several paths have the same cost. The check of the 40 input files includes this table, and EVCAR checks it again before it starts an example from the package.

The runtime needs a population with vehicle and daily activity fields, a road/station network with compatible district identifiers, electrical settings, source tables and the relevant reference conditions. The calibrated policy is defined for the six districts of the case study. A different number of districts needs its own adapter and policy configuration.

For a custom experiment:

1. Copy the matching JSON from `src/evcar_recovery/_examples` to your own settings file.
2. Replace the population, network and power system inputs with your compatible files. Keep their schema, units and district mapping. Supply normal reference envelopes and controller thresholds that suit the new conditions.
3. Prepare with the matching mode and your own input folder:

```sh
python3.11 evcar.py prepare --settings my-settings.json --mode both --allow-custom-inputs --data-dir /path/to/my-inputs --work-dir ./work/my-case
python3.11 evcar.py validate --work-dir ./work/my-case
python3.11 evcar.py run --work-dir ./work/my-case
```

The mode IDs are `neither` (Without EVCAR), `redistribution` (Redistribution Agent only), `charging` (District Charging Agents only) and `both` (both agents together). Start from the example with that mode: the settings file contains the controller structure, timing and information rules used in the paper, while the mode selects the agents and their supported runtime setup. EVCAR labels custom settings as custom; the package does not claim that an arbitrary settings file reproduces a paper result.

`--allow-custom-inputs` skips the hash check of the example inputs but still requires the input file names. It does not create replacement population or source data, and it does not validate a new policy for a different network. In this custom input mode, EVCAR does not copy the saved routing table of the examples; the runtime can build and save routes for the supplied network. Keep compatible file schemas and update the configured paths. Changes to capacity, fleet composition, private charging access or topology may need different normal reference conditions and a new assessment of the policy.

EVCAR resolves paths beginning `@data/`, `@inputs/`, `@policy/` and `@work/` when it creates the working folder. Battery state is percent, charging energy is kWh, charging power is kW, time is hours, grid loads are MW and reactive loads Mvar where specified. The software downloads and uploads no data.
