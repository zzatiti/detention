# Ghost AI experiments

Bot player: collects 3 keys, flees to a hiding place when the ghost is within 16 m (cupboard 85% of the time), then exits. Round limit 200 s (reaching it counts as a survival).

## A. Ghost comparison (25 identical seeds per ghost)

| ghost | caught | escaped | timeout | mean time (s) | belief on player | belief error (m) | entropy |
|---|---|---|---|---|---|---|---|
| patrol | 92% | 0% | 8% | 62 ± 22 | - | - | - |
| hmm_noneg | 100% | 0% | 0% | 54 ± 18 | 0.067 | 4.1 | 4.90 |
| hmm_nonoise | 96% | 0% | 4% | 58 ± 20 | 0.067 | 11.8 | 6.24 |
| hmm_nomem | 100% | 0% | 0% | 43 ± 12 | 0.086 | 5.2 | 4.52 |
| hmm | 100% | 0% | 0% | 43 ± 12 | 0.086 | 5.2 | 4.52 |
| omniscient | 100% | 0% | 0% | 25 ± 1 | - | - | - |

## B. Does the hiding memory help? (same player, many rounds)

10 players x 8 rounds. The player hides in cupboards ~85% of the time.

| round | ghost's cupboard prior (hmm) | caught while hiding: hmm | caught while hiding: hmm_nomem | round length hmm (s) | round length hmm_nomem (s) |
|---|---|---|---|---|---|
| 1 | 0.50 | 0% | 0% | 50 | 50 |
| 2 | 0.49 | 50% | 50% | 74 | 74 |
| 3 | 0.60 | 20% | 30% | 62 | 70 |
| 4 | 0.68 | 30% | 20% | 59 | 63 |
| 5 | 0.69 | 20% | 30% | 61 | 81 |
| 6 | 0.69 | 30% | 30% | 49 | 54 |
| 7 | 0.73 | 60% | 50% | 41 | 51 |
| 8 | 0.73 | 30% | 30% | 71 | 65 |

Later rounds (5-8), rounds where the player hid: caught while hiding hmm 14/24, hmm_nomem 14/23.
