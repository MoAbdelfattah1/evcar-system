# Licences and notices

EVCAR is released under the GNU General Public License version 3 or any later version (GPL-3.0-or-later); the full text is in `LICENSE`. This applies to all code in this distribution written by the author, including the EVCN-Simulator engine version under `src/evcar_recovery/_runtime/` and the preparation modules under `src/evcar_recovery/_full_paper/acquisition/vendor/`.

## Engine copy with unchanged code

The engine under `src/evcar_recovery/_runtime/` keeps the code with which it produced the saved results, because EVCAR checks every file of it against its stored SHA256 hash before an example runs; for this release only the wording of eight comment or docstring lines in four of its files changed, and `src/evcar_recovery/_runtime/source_documentation_changes.json` lists the original and revised SHA256 of these files. It therefore still contains the file `base/LICENSE.source` with an earlier MIT text by Mohamed Abdelfattah, an engine version label from the development history, a source label in `viz/network_adapters.py` that wrongly calls the Sioux Falls data "CC-BY-SA", and a source label in `network/network_source.py` that wrongly calls the engine "MIT" and the Sioux Falls trip table "public-domain" (the correct terms are given below). The copyright holder releases this engine copy, like the rest of this distribution, under GPL-3.0-or-later; the earlier text is kept only so that the stored file hashes stay unchanged. Some unchanged scripts and provenance records also keep the file paths of the machines on which the original runs were made, and the comments in the engine keep internal development labels (version and review item numbers). The software does not open these paths, and the labels do not affect any calculation.

## Third party components included in this distribution

- Plotly.js (basic bundle), MIT License, `evcar_dashboard/docs/PLOTLY_LICENSE.txt` and `evcar_dashboard/static/vendor/plotly/plotly-basic.min.js.LICENSE.txt`.
- Leaflet, BSD 2-Clause License, `evcar_dashboard/docs/LEAFLET_LICENSE.txt`.

Python dependencies are not bundled; they keep their own licences when installed.

## Data

The software licence does not cover input data; the six district case dataset carries its own licence and source notices. The road network of the case is adapted from the Sioux Falls test network (LeBlanc, Morlok and Pierskalla 1975), which Transportation Networks for Research (https://github.com/bstabler/TransportationNetworks) provides for academic research use without an open licence, and it is therefore not included here. The dashboard map shows the district outlines; `evcar dashboard-map` adds the roads, charging stations, homes, workplaces and shops from the user's own copy of the six district dataset to the file `evcar_dashboard/data/maps_local.js`, which is not part of the software and keeps the conditions of that source.
