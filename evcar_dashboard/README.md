# EVCAR results dashboard

A visual summary of the example of the EVCAR paper: a 24 hour power outage of District 4 in the six district case with
3,500 EVs. It runs no simulation; it shows stored results.

## Open

Open `index.html` in a current web browser (Chrome, Edge, Firefox or Safari). No internet connection and no installation
are needed. Alternatively, run `python3 -m http.server 8000` in this folder and open http://127.0.0.1:8000/.

## Roads, charging stations and places of the six district case

The road layout of the six district case comes from the Sioux Falls test network, which the software does not include (see
the licences below). Without it, the map shows the district outlines. To add the roads, the 132 charging stations and the
homes of EV owners, workplaces and shops and other destinations, run, in the software folder, with your own copy of the six
district dataset:

```sh
python3.11 evcar.py dashboard-map --data-dir /path/to/evcn_case_data/six_district_recovery
```

The command reads the road and station tables and the population of the EVCAR examples from the dataset, checks them
against their stored checksums and the result against the original map of this dashboard, and writes `data/maps_local.js`.
It runs no simulation and writes nothing if a check fails. Reload the page to see the map. The roads in the new file are
derived from the Sioux Falls network and keep the conditions of that source.

## What it shows

You can switch between both agents, the Redistribution Agent only and the District Charging Agents only. The paper uses
one simulation per setting, and so does this page.

- **Charts:** the curves of Figure 5 of the paper: utilisation factor increase, connection reliability change and
  waiting time in the districts receiving the moved public charging requests (Districts 2, 3, 5 and 6), from the start
  of the outage to 72 h after it. The black line is the same outage without a recovery system; the shading shows where
  the setting is better or worse than no recovery system; the dashed line is the same simulation without outage. The
  waiting time is the time that 95 % of charging EVs at public charging points in these districts do not exceed, over a
  moving 4 hour window, as in the EVCAR paper.
- **Map:** built up every 30 minutes from the start of the outage, from the simulation of the chosen setting, and it
  keeps building up after power returns, because EVCAR stays active until normal operation returns. Where the
  Redistribution Agent acts (both agents, Redistribution Agent only) it shows where the moved public charging requests
  go, as in Figure 6; where the District Charging Agents act (both agents, District Charging Agents only) it shows how
  much charge each district allows, as in Figure 7. With both agents, at the end of the outage, the map equals the
  paper's maps. District 4 is hatched while it has no power.

The page opens with the full curves and the map at the end of the outage; Play shows the results over time from the
start of the outage. A click on District 2, 3, 5 or 6 adds that district's utilisation factor increase; a click on any
district shows its values; a second click, or "Show all", shows all again.

## How to cite

Please cite the software: Mohamed Abdelfattah, EVCAR: An Adaptive Recovery System for Electric Vehicle Charging Networks
after Power Outages, version 1.0.0, Zenodo, https://doi.org/10.5281/zenodo.24664740, built on EVCN-Simulator
version 1.0.0, https://doi.org/10.5281/zenodo.24664738.

## Links

- Code: https://github.com/MoAbdelfattah1/evcar-system
- Data of the six district case: https://doi.org/10.5281/zenodo.24664742

## Licences and data sources

The page code (`index.html`, `static/app.js`, `static/app.css`) is © 2026 Mohamed Abdelfattah and Technische Universität
Berlin, released under the GNU General Public License version 3 or any later version (GPL-3.0-or-later, `LICENSE`). The licence covers the
code only. The map data in `data/` keep the licences of their sources:

- **Six district road layout** (not included in the software; `data/maps.js` keeps the district outlines only, and `evcar dashboard-map` writes the roads, charging stations and places to `data/maps_local.js` from your own copy of the six district dataset): adapted from the Sioux Falls test network of Transportation Networks for
  Research Core Team, *Transportation Networks for Research*, https://github.com/bstabler/TransportationNetworks;
  original network LeBlanc, Morlok and Pierskalla (1975), https://doi.org/10.1016/0041-1647(75)90030-1. The repository
  provides its data sets for academic research purposes only and states no open licence; this layout is therefore not
  covered by the GPL licence of this page.
- **Libraries:** Leaflet (BSD 2-Clause, `docs/LEAFLET_LICENSE.txt`) and Plotly.js (MIT, `docs/PLOTLY_LICENSE.txt`); the
  copyright notices are kept in the bundled files.

## How this example is built

Clicking "How this example is built" (in the source line at the top right of the map) shows this text on the page.

- **Road network (shown on the map after `evcar dashboard-map`):** Sioux Falls test network (LeBlanc et al., 1975, [doi:10.1016/0041-1647(75)90030-1](https://doi.org/10.1016/0041-1647(75)90030-1)), from Transportation Networks for Research, [SiouxFalls files](https://github.com/bstabler/TransportationNetworks/tree/master/SiouxFalls) (for academic research use). Each district uses one copy of it. The network is not included in the software; the map draws it from your own copy of the six district dataset after you run `evcar dashboard-map`.
- **EVs, travel and charging:** A reduced version of the six district case of EVCN-Simulator, [doi:10.5281/zenodo.24664738](https://doi.org/10.5281/zenodo.24664738): 3,500 EVs with their weekly travel, and 268 public charging points at 132 stations.
- **Power grid:** Roy Billinton Test System: Billinton et al. (1989), [doi:10.1109/59.32623](https://doi.org/10.1109/59.32623); Allan et al. (1991), [doi:10.1109/59.76730](https://doi.org/10.1109/59.76730); P. Bangalore (2011), master's thesis, Chalmers University of Technology, [PDF](https://publications.lib.chalmers.se/records/fulltext/152475.pdf). Each district is connected to one node (bus) of the test system. EVCN-Simulator adds each district's charging load to its bus and computes the voltages and the line loading.
- **Outage:** District 4 without power for 24 hours, a scenario chosen for this study.

Building on EVCN-Simulator, which simulates the EVs, the charging points and the power grid from these inputs, EVCAR coordinates the recovery of the charging network during and after the outage: its two agents move charging requests to other districts and set how much charge each EV may take. The authors describe the model and its sources in the EVCAR paper.
