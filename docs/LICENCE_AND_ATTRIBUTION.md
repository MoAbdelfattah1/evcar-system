# Licence and attribution

EVCAR is released under the GNU General Public License version 3 or any later version (GPL-3.0-or-later, `LICENSE`). `THIRD_PARTY_NOTICES.md` lists the bundled third party components (Plotly.js and Leaflet) and explains why the code of the included engine copy is kept unchanged. Copyright 2026 Mohamed Abdelfattah and Technische Universität Berlin. Authorship is stated in `CITATION.cff`.

NSGA-II is the established algorithm described by Deb et al. (2002), DOI 10.1109/4235.996017. The source code of the original optimisation search is kept unchanged in `advanced/original_calibration/`; the installed commands analyse the saved history of that search and apply the fixed policy c06 instead of launching a new search. NumPy, SciPy, pandas, NetworkX, pandapower, PyYAML, pyproj, Matplotlib, tqdm and pyarrow are dependencies, not EVCAR implementations; their own licence terms apply. The distribution includes no source code of these dependencies.

Input data are separate from the software. This software distribution does not include population and network inputs, Berlin activity plans or raw simulation runs. The six district case data, including the saved EVCAR measurements, are archived at https://doi.org/10.5281/zenodo.24664742 under their own terms.
