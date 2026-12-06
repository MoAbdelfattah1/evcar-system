# Preparing the network display tables for the paper figures

These scripts recreate the road display tables used by the EVCN-Simulator and EVCAR paper figures. They download the original Sioux Falls files directly from Transportation Networks for Research, then apply the original six district network constructor and the original case settings. They do not run a simulation.

This code deliberately leaves out the provider's source files and the prepared display CSV files. Read the source use notice of the provider's repository before downloading: https://github.com/bstabler/TransportationNetworks#license . That notice specifies academic research use; this tool grants no unrestricted licence to redistribute the source data.

## Download and prepare

Use Python 3.11.7 and the checked package versions in `requirements.txt`. Downloading the source files needs internet access and a valid TLS certificate store. The `curl` option uses the system downloader with TLS verification switched on; no certificate check is switched off.

```sh
python /path/to/acquire_native.py --transport curl --output /path/to/new_native_directory
python /path/to/prepare_display_network.py \
  --native-root /path/to/new_native_directory \
  --output /path/to/new_network_directory
python /path/to/verify_display_tables.py \
  --network-root /path/to/new_network_directory \
  --profile source-acquired-tntp-v1
```

All output directories must be new or empty. The download command `acquire_native.py` fetches four specific source files and checks their SHA256 hashes before writing any scientific input. If a file at the provider changes, it stops. The constructor reads the original node and network files; the flow and trip files are checked against the source edition used originally but supply no values to these display tables.

The new network directory contains `district_nodes.csv`, `district_links.csv`, `district_stations.csv` and a preparation receipt. It recreates 123 nodes, 436 links and 228 stations with 1,600 charging points. The same links and nodes serve both original network figures of the EVCAR paper. These tables serve the display of the saved results; they do not replace the reduced EVCAR simulation fleet.

## Original preparation code and settings

The three modules in `vendor/evcn` are unchanged copies of the original network constructor, configuration helpers and BPR function from the engine version that produced the saved runs. The two small package initialisers keep these preparation modules separate from the engine. `vendor/LICENSE.original` states that they are licensed under GPL-3.0-or-later as part of EVCAR; no data licence is derived from it.

`authored_settings/network_configuration.json` holds the original case's six district layout positions, district types, border/anchor controls, charger allocations, placement weights, length scale and seed. It contains no Sioux Falls coordinates from the provider files, no edge list and no copied prepared table. The two CSV files of road settings supply the configured speeds and capacities that the original constructor uses. Their historical source comments document where the values came from; these settings should not be presented as newly verified measured values or as mandatory values prescribed word for word by the cited guidance.

## Accepted versions of the display tables

By default, the analysis uses the original display tables saved with the results; this default profile is called `retained-exact`. The optional profile `source-acquired-tntp-v1` accepts tables prepared with these scripts from newly downloaded Sioux Falls files; `DISPLAY_TABLE_CERTIFICATE.json` documents their hashes and fingerprints separately. It applies only to the nine display files of the saved results that the certificate lists.

The link table is recreated byte for byte. The node and station files differ only in the final floating point digits of `x` and `y`, by at most 1.95e-16 in the checked environment. This comes from the constructor's least squares layout calculation. Every other cell value, the column order and the row order match the original table. The preparation uses no coordinate corrections derived from the target tables, no alternative topology, no manual placement changes and no hidden copy of the target values.

`verify_display_tables.py` accepts only the known hash for the chosen profile and then checks the schema, the row count, a fingerprint of all values other than coordinates and a canonical fingerprint of the coordinates alone. It does not accept other changes merely because they look small. Other environments may write the floating point numbers differently; this version does not silently accept such a file. Keep the diagnostic output and establish the hashes of such a file in a separate step.

## Using the prepared files

The `members` array of the certificate maps each distinct output file to the nine relative paths that the analysis workflows for the saved results expect. Install the prepared files at those paths in a new local data folder and choose the profile `source-acquired-tntp-v1` in the analysis command. Do not overwrite existing files.

The public preparation code can accompany the software; the datasets can include download instructions and hashes. Provider data downloaded locally and display tables prepared from them locally remain subject to the source use conditions of the provider. These commands upload nothing and change no licence.
