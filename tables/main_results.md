# Main table generated from experiment artifacts

The GUI-Odyssey effectiveness row is the frozen fresh-episode R088 evaluation.

## A. Grammar-closure effectiveness

| Dataset / split | States (episodes) | Generated bank | Grammar-closed (ours) | **Gain (pp)** | Seed-wise 95% CI envelope |
|---|---:|---:|---:|---:|---:|
| GUIOdyssey Task (fresh held-out) | 15,468 (935) | 43.87 +/- 0.09 | 48.53 +/- 0.17 | **+4.65 +/- 0.15** | [+3.92, +5.37] |
| AndroidControl-High | 7,708 (1,412) | 50.47 +/- 0.01 | 52.65 +/- 0.01 | **+2.18 +/- 0.03** | [+1.75, +2.63] |
| MobiBench extra | 2,387 (375) | 43.67 +/- 0.36 | 51.04 +/- 0.31 | **+7.37 +/- 0.19** | [+5.97, +8.76] |

## B. Adaptive-compute operating point

| Dataset / split | Cheap bank | CEV@75% | Full bank | **Gain over cheap (pp)** | Drafts / state | Draft reduction |
|---|---:|---:|---:|---:|---:|---:|
| GUIOdyssey Task (OOF) | 50.47 +/- 0.07 | 51.41 +/- 0.12 | 51.54 +/- 0.14 | **+0.94** | 9.74 | 18.8% |
| AndroidControl-High (OOF) | 52.40 +/- 0.03 | 52.56 +/- 0.01 | 52.56 +/- 0.02 | **+0.16** | 9.79 | 18.5% |
| MobiBench extra (OOF) | 49.13 +/- 0.19 | 50.66 +/- 0.36 | 50.82 +/- 0.38 | **+1.54** | 9.71 | 19.1% |

Rates are percentages (mean +/- sample standard deviation across seeds 17/29/43).
The CI column is the conservative envelope from the three seed-wise paired episode-cluster 95% intervals.
The effectiveness and staged-efficiency blocks use their respective matched verifier protocols and should not be subtracted across blocks.
