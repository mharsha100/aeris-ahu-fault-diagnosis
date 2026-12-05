# Fitted runtime and source attribution

[Install script](../scripts/install_runtime.py) verifies [runtime.zip](runtime.zip) against [SHA-256](runtime.sha256) and extracts into ignored data/. Obtain both from a trusted revision. A matching digest detects accidental changes, not a malicious replacement of both files. Python model deserialization can execute code.

The approximately 55 MiB archive carries only the deployed source model, promoted demonstration V1/V2, deployment selection, and derived windows, metadata and evaluation references needed for protected-window checks, replay, learning and comparisons. It excludes the original bulk downloads, unrelated training runs, accounts and live feedback. Each individual Git object fits the hosting limit. For substantially larger future releases use versioned release assets or LFS. The raw downloads are unnecessary for the supported demo.

## Data credits

- N. Ghalamsiah et al., [Labeled Datasets for Air Handling Units Operating in Faulted and Fault-free States, version 3](https://doi.org/10.6084/m9.figshare.29297999.v3), Figshare, 2025. [Dataset paper](https://doi.org/10.1038/s41597-025-06179-y).
- G. Lin and R. Mitchell, [Data Sets for Evaluation of Building Fault Detection and Diagnostics Algorithms](https://doi.org/10.25984/1824861), Lawrence Berkeley National Laboratory, OEDI, 2019.

The source releases are credited under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Retain attribution and identify modifications when redistributing derived data. AERIS selects 45 simulated G36 weekly files and two physical FLEXLAB recordings, harmonizes units and channels, filters active operating intervals, partitions by day, and constructs 15-minute windows at five-minute strides. These changes and training are project work. The original authors do not endorse the system.

Source training, selection, calibration and later-day counts are 27,720, 6,930, 6,930 and 6,929. Target adaptation, feedback and retrospective evaluation counts are 1,420, 1,136 and 1,136. Shared weather and overlapping windows limit independence. Evaluation labels were historically exposed. The [samples](../samples/) are selected source validation cases. Keep them out of genuine feedback.

For research beyond the demo, obtain the two releases above. Start with [the inventory](../scripts/01_inventory.py), [channel preparation](../scripts/02_prepare_data.py) and [day/window preparation](../scripts/03_make_splits_windows.py). Consult the dated experiment manifests before comparing scores. The historical architecture studies, later boosting refinement and learning rehearsal are distinct steps. The archived run scripts do not constitute a single deterministic rebuild of every past experiment.
