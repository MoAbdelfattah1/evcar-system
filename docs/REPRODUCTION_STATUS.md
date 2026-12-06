# Scope of the examples

The public examples are four D4 power outage cases from the paper and one normal operation reference run from the study. The outage lasts 24 hours. Each outage example keeps its nine day simulation horizon and the normal reference its fourteen days, with the original two day warm up. These examples are a sample of the paper's cases, not a full catalogue of its experiments.

The normal reference uses its own saved settings, with the outage switched off and a recovery monitor that only logs. It was not constructed by switching off the outage in another example. It keeps its original reference input values. The examples keep their scientific settings; the packaging changed only paths, output identifiers and local provenance details that do not affect any calculation.

One shared runtime and the overlays that add the recovery mechanisms rebuild the execution setup of each example. All 126 files are checked against their stored hashes before use. This keeps the supported mechanisms unchanged, without changing the scientific source logic or merging distinct behaviours by assumption.

The checks confirm local preparation, loading of the saved policy and validation of the configuration. They do not claim a full numerical rerun of every study result, empirical validation or compatibility with an untested environment. A run with custom inputs remains a separate experiment with its own assumptions. Packaging the examples does not perform the full numerical studies or a recalibration.
