# Bits-per-round law: best number of rounds against the budget
BiLSTM, head selection, UD English EWT, seeds 0–2. Every chunk sends B sign bits in total, B/R after each of R passes. Error % on crossing arcs (all arcs in brackets), seed-averaged per arc. *Best R* = lowest crossing error; the next columns compare it with its neighbours (positive = best R is better), seed-level Welch 95% CIs over the 3 seeds.

Hypothesis before running: best R ≈ B / 32 (2, 4, 8 for B = 64, 128, 256). Alternative: best R = 4 at every budget. The EWT BiLSTM rows were the test; German and the transformer were added afterwards as replications.

## BiLSTM, UD English EWT, blocks of 2 (18119 crossing arcs)

| budget B | R = 1 | R = 2 | R = 4 | R = 8 | R = 16 | best R | best vs R/2 | best vs 2R |
|---|---|---|---|---|---|---|---|---|
| 64 | 17.6 (15.5) | 14.4 (12.8) | 13.9 (12.4) | 15.7 (14.1) | 72.7 (63.4) | 4 | +0.4 [-0.3, +1.2] | +1.8 [+0.3, +3.2] |
| 128 | 17.7 (15.6) | 14.3 (12.8) | 13.6 (12.2) | 15.2 (13.6) | 76.6 (66.2) | 4 | +0.7 [+0.1, +1.3] | +1.5 [+0.9, +2.1] |
| 256 | 17.7 (15.7) | 14.3 (12.8) | 14.0 (12.6) | 15.3 (13.7) | 77.0 (67.1) | 4 | +0.3 [-0.2, +0.9] | +1.2 [+0.5, +1.9] |

_Depth only (R × 0, same passes, no messages), crossing error:_ R = 1: 23.1, R = 2: 22.4, R = 4: 22.4, R = 8: 23.7, R = 16: 27.0

_Best bits per round (B / best R):_ B = 64: 16 bits × 4, B = 128: 32 bits × 4, B = 256: 64 bits × 4

## BiLSTM, UD English EWT, blocks of 4 (11796 crossing arcs)

| budget B | R = 1 | R = 2 | R = 4 | R = 8 | R = 16 | best R | best vs R/2 | best vs 2R |
|---|---|---|---|---|---|---|---|---|
| 64 | 19.0 (13.8) | 17.7 (13.1) | 16.9 (12.5) | 17.7 (13.2) | 81.1 (65.9) | 4 | +0.8 [+0.3, +1.2] | +0.8 [+0.1, +1.5] |
| 128 | 19.3 (14.0) | 17.4 (12.7) | 16.4 (12.3) | 18.5 (13.7) | 81.3 (65.5) | 4 | +1.0 [+0.1, +1.8] | +2.0 [+0.5, +3.6] |
| 256 | 19.4 (13.9) | 17.3 (12.7) | 16.5 (12.2) | 18.0 (13.3) | 81.3 (65.9) | 4 | +0.8 [-0.1, +1.6] | +1.4 [+0.3, +2.6] |

_Depth only (R × 0, same passes, no messages), crossing error:_ R = 1: 21.6, R = 2: 20.7, R = 4: 20.4, R = 8: 21.3, R = 16: 63.2

_Best bits per round (B / best R):_ B = 64: 16 bits × 4, B = 128: 32 bits × 4, B = 256: 64 bits × 4

## BiLSTM, UD German GSD, blocks of 2 (12319 crossing arcs)

| budget B | R = 1 | R = 2 | R = 4 | R = 8 | R = 16 | best R | best vs R/2 | best vs 2R |
|---|---|---|---|---|---|---|---|---|
| 64 | 19.1 (17.1) | 16.9 (15.2) | 16.1 (14.7) | 17.1 (15.6) | – (0 seeds) | 4 | +0.8 [+0.3, +1.3] | +1.0 [-0.3, +2.3] |
| 128 | 19.4 (17.3) | 16.5 (15.0) | 15.7 (14.2) | 17.3 (15.8) | – (0 seeds) | 4 | +0.8 [+0.3, +1.4] | +1.6 [-1.4, +4.6] |
| 256 | 19.5 (17.5) | 16.9 (15.3) | 15.8 (14.4) | 17.7 (16.1) | – (0 seeds) | 4 | +1.1 [-0.0, +2.3] | +1.9 [+0.5, +3.3] |

_Depth only (R × 0, same passes, no messages), crossing error:_ R = 1: 23.3, R = 2: 23.3, R = 4: 22.8, R = 8: 23.4, R = 16: –

_Best bits per round (B / best R):_ B = 64: 16 bits × 4, B = 128: 32 bits × 4, B = 256: 64 bits × 4

## BiLSTM, UD German GSD, blocks of 4 (8747 crossing arcs)

| budget B | R = 1 | R = 2 | R = 4 | R = 8 | R = 16 | best R | best vs R/2 | best vs 2R |
|---|---|---|---|---|---|---|---|---|
| 64 | 19.8 (15.9) | 18.7 (15.2) | 18.2 (14.9) | 18.8 (15.5) | – (0 seeds) | 4 | +0.5 [-0.0, +1.1] | +0.7 [-0.1, +1.5] |
| 128 | 19.9 (16.0) | 18.6 (15.1) | 18.2 (15.0) | 18.2 (15.1) | – (0 seeds) | 4 | +0.4 [-0.4, +1.1] | +0.0 [-0.8, +0.8] |
| 256 | 20.1 (16.2) | 18.4 (15.0) | 18.0 (15.0) | 18.6 (15.4) | – (0 seeds) | 4 | +0.3 [-0.8, +1.5] | +0.6 [-0.5, +1.7] |

_Depth only (R × 0, same passes, no messages), crossing error:_ R = 1: 22.5, R = 2: 21.7, R = 4: 21.6, R = 8: 22.1, R = 16: –

_Best bits per round (B / best R):_ B = 64: 16 bits × 4, B = 128: 32 bits × 4, B = 256: 64 bits × 4

## Transformer (8 layers), UD English EWT, blocks of 2 (18119 crossing arcs)

| budget B | R = 1 | R = 2 | R = 4 | R = 8 | R = 16 | best R | best vs R/2 | best vs 2R |
|---|---|---|---|---|---|---|---|---|
| 64 | 18.3 (16.3) | 16.7 (14.9) | 16.5 (14.7) | 15.9 (14.3) | – (0 seeds) | 8 | +0.6 [-0.4, +1.6] | – |
| 128 | 18.8 (16.7) | 17.2 (15.4) | 16.1 (14.4) | 15.7 (14.0) | – (0 seeds) | 8 | +0.4 [-0.4, +1.2] | – |
| 256 | 18.9 (16.8) | 17.2 (15.3) | 15.3 (13.7) | 15.3 (13.8) | – (0 seeds) | 4 | +1.9 [+0.6, +3.2] | +0.1 [-0.8, +1.0] |

_Best bits per round (B / best R):_ B = 64: 8 bits × 8, B = 128: 16 bits × 8, B = 256: 64 bits × 4

_R = 16 did not train_: 16 stacked BiLSTM passes give test UAS of about 31–42% with messages (logs/law.log), below the no-message 1-pass model, so R = 16 cells are optimisation failures, not evidence about rounds. Best R is taken over R ≤ 8.
