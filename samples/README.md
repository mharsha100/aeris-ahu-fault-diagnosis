# Five demonstration inputs

Use **Demonstration** and keep independent inspection unchecked. These are public simulated source-validation windows selected to exercise specific outputs. They are unsuitable for estimating accuracy. See [credits and transformations](../artifacts/README.md).

| File | AHU setting | Source validation index (zero based) | Expected saved demonstration V2 output |
|---|---|---:|---|
| 01_AERIS_Normal.csv | CoolingSeason | 116 | Normal |
| 02_AERIS_Damper_Fault.csv | CoolingSeason | 184 | Damper fault |
| 03_AERIS_Cooling_Valve_Fault.csv | CoolingSeason | 1533 | Cooling valve fault |
| 04_AERIS_Heating_Valve_Fault.csv | HeatingSeason | 3895 | Heating valve fault |
| 05_AERIS_Bad_Input_14_Rows.csv | CoolingSeason | Truncated example | Reject before prediction |

The header gives channel order. Time is in seconds at 60-second intervals. Temperatures are Celsius, commands are fractions, and fan status and occupancy are binary. Upload the file unchanged. An uploaded example can still require review even when the predicted class matches its name. The heating example is simulated source data. V2 had zero heating recall on the separate physical target evaluation.
