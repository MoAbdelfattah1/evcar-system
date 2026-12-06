# Four recovery modes

| Example | Mode | Charging recommendations | Session energy |
|---|---|---|---|
| `without-evcar` | Without EVCAR | Ordinary driver choices | Ordinary charging |
| `redistribution` | Redistribution Agent only | Recovery recommendations | Ordinary charging |
| `charging` | District Charging Agents only | Ordinary driver choices | Recovery energy allowance |
| `both` | Both agents together | Recovery recommendations | Recovery energy allowance |

The policy settings stay fixed during a run, while the decisions respond to current conditions. The single agent examples use the settings applied in the paper's comparisons of the individual agents; they are not separately recalibrated policies.

The near normal charging allowances of the policy are 1.0, 0.8, 0.8 and 0.7 for the critical, low, medium and high battery classes. The stressed allowances are 0.8, 0.5, 0.1 and 0.1. The three capacity fractions are 0.1 and the stress boundaries are 0.08 and 0.57. The allowances applied in a run also pass the original checks for priority, minimum energy and onward travel.

After power returns, the recovery recommendations also apply the information rules of the paper, including night charging below 20% battery state, a normal top up threshold of 50% and information on free chargers after the period of heightened demand. The duration gates and the short outage mechanism remain available when a compatible custom configuration switches them on.

The saved policy loader applies the stored values without searching during the run. The original acceptance metadata are kept; they do not establish empirical validation. The saved results in the separate case dataset support the calculations of the original search history and parameters. The standard commands run no optimisation. The source archive keeps the original calibration package separately in `advanced/original_calibration/`; its historical paths and external training records need explicit preparation before use. Raw simulation records of the search are not included. The software uses policy c06, the policy chosen for the paper, not the automatic knee point of the Pareto front.
