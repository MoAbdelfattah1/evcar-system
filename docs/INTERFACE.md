# Interface between EVCAR and EVCN-Simulator

For each EV that requests charging, EVCAR uses its battery state, location, reachable chargers, the energy needed for onward travel and whether it can charge later at a private charger with power. The network information includes free capacity, approaching vehicles, queues, charging service, utilisation, electrical loading, voltage deviation and power status. The Redistribution Agent observes the network. Each District Charging Agent responds to conditions in its own district and to the requesting EV.

The Redistribution Agent decides which chargers to offer after checks of power, range, capacity reserve and priority. The driver then chooses among them with the original driver choice rule. The District Charging Agent sets the fraction of the ordinary requested top up that the EV may charge. EVCN-Simulator carries out travel, queueing, charging, battery updates and electrical operation; the resulting conditions feed later decisions.

Preparing an example builds a separate execution folder from the shared runtime and the overlays that add the recovery mechanisms; every file is checked against its stored hash. A separate Python process validates or runs it. The saved policy example only shows how the policy looks up a decision; a full simulation also needs the charging executor, the recovery monitor and the information routines.

The outputs follow the settings of the chosen example. The paper results command calculates the paper's original measures from finished results and the matched normal reference; see [calculating the paper results](REPRODUCING_PAPER_RESULTS.md).
