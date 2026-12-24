# Non-chained control: part-of-speech tagging (pre-registered, PREREG_tagging.md)
UPOS tagging from words only, UD English EWT, BiLSTM, same chunks, 128-bit channel and rounds grid as REPORT_rounds.md. Token error % on test, mean over seeds. Intervals: seed-level Welch 95% CIs. *Interaction* = error(R passes, 128 bits once) − error(R × 128/R): bits and passes matched, only the number of exchanges differs. *Ratio* = interaction / chunking cost (error(1 × 0) − error(full)). Head selection rows use the existing results/rounds runs (all arcs, same seeds and block sizes).


## Blocks of 2

| tagging, all tokens | full | 1 × 0 | 1 × 128 | R=2: 2 × 64 / once / 2 × 0 | R=4: 4 × 32 / once / 4 × 0 | R=8: 8 × 16 / once / 8 × 0 |
|---|---|---|---|---|---|---|
| error % | 7.59 | 11.28 | 8.84 | 8.29 / 8.38 / 11.46 | 8.42 / 8.68 / 11.61 | 9.12 / 9.25 / 11.99 |

_tagging, all tokens, 5 seeds_: chunking cost +3.7 [+3.5, +3.9]; message gain (1 × 0 − 1 × 128) +2.4 [+2.1, +2.8]; R = 2: interaction +0.1 [-0.3, +0.4], ratio 0.03, depth -0.2 [-0.4, +0.1]; R = 4: interaction +0.3 [-0.1, +0.7], ratio 0.07, depth -0.3 [-0.6, -0.1]; R = 8: interaction +0.1 [-0.1, +0.4], ratio 0.04, depth -0.7 [-1.2, -0.2]

| tagging, ambiguous words | full | 1 × 0 | 1 × 128 | R=2: 2 × 64 / once / 2 × 0 | R=4: 4 × 32 / once / 4 × 0 | R=8: 8 × 16 / once / 8 × 0 |
|---|---|---|---|---|---|---|
| error % | 10.05 | 15.27 | 11.83 | 11.08 / 11.21 / 15.50 | 11.25 / 11.57 / 15.63 | 12.08 / 12.29 / 16.10 |

_tagging, ambiguous words, 5 seeds_: chunking cost +5.2 [+4.9, +5.6]; message gain (1 × 0 − 1 × 128) +3.4 [+3.0, +3.9]; R = 2: interaction +0.1 [-0.3, +0.6], ratio 0.03, depth -0.2 [-0.6, +0.1]; R = 4: interaction +0.3 [-0.2, +0.9], ratio 0.06, depth -0.4 [-0.7, -0.1]; R = 8: interaction +0.2 [-0.1, +0.5], ratio 0.04, depth -0.8 [-1.4, -0.3]

| head selection, all arcs | full | 1 × 0 | 1 × 128 | R=2: 2 × 64 / once / 2 × 0 | R=4: 4 × 32 / once / 4 × 0 | R=8: 8 × 16 / once / 8 × 0 |
|---|---|---|---|---|---|---|
| error % | 11.05 | 19.81 | 15.19 | 12.67 / 13.41 / 19.34 | 12.01 / 13.30 / 19.45 | 13.29 / 14.34 / 20.39 |

_head selection, all arcs, 5 seeds_: chunking cost +8.8 [+8.2, +9.3]; message gain (1 × 0 − 1 × 128) +4.6 [+4.3, +5.0]; R = 2: interaction +0.7 [+0.2, +1.3], ratio 0.08, depth +0.5 [+0.1, +0.8]; R = 4: interaction +1.3 [+0.9, +1.6], ratio 0.15, depth +0.4 [+0.0, +0.7]; R = 8: interaction +1.0 [+0.3, +1.8], ratio 0.12, depth -0.6 [-0.9, -0.2]

| head selection, crossing arcs | full | 1 × 0 | 1 × 128 | R=2: 2 × 64 / once / 2 × 0 | R=4: 4 × 32 / once / 4 × 0 | R=8: 8 × 16 / once / 8 × 0 |
|---|---|---|---|---|---|---|
| error % | 12.45 | 23.08 | 17.52 | 14.42 / 15.38 / 22.45 | 13.69 / 15.18 / 22.56 | 15.16 / 16.37 / 23.60 |

_head selection, crossing arcs, 5 seeds_: chunking cost +10.6 [+10.1, +11.2]; message gain (1 × 0 − 1 × 128) +5.6 [+5.1, +6.0]; R = 2: interaction +1.0 [+0.4, +1.5], ratio 0.09, depth +0.6 [+0.2, +1.1]; R = 4: interaction +1.5 [+1.1, +1.9], ratio 0.14, depth +0.5 [+0.0, +1.0]; R = 8: interaction +1.2 [+0.3, +2.1], ratio 0.11, depth -0.5 [-1.0, -0.0]


## Blocks of 4

| tagging, all tokens | full | 1 × 0 | 1 × 128 | R=2: 2 × 64 / once / 2 × 0 | R=4: 4 × 32 / once / 4 × 0 | R=8: 8 × 16 / once / 8 × 0 |
|---|---|---|---|---|---|---|
| error % | 7.59 | 9.46 | 8.55 | 8.09 / 8.25 / 9.35 | 8.21 / 8.30 / 9.36 | 9.11 / 9.19 / 9.87 |

_tagging, all tokens, 5 seeds_: chunking cost +1.9 [+1.6, +2.1]; message gain (1 × 0 − 1 × 128) +0.9 [+0.6, +1.2]; R = 2: interaction +0.2 [-0.1, +0.4], ratio 0.09, depth +0.1 [-0.2, +0.5]; R = 4: interaction +0.1 [-0.1, +0.3], ratio 0.05, depth +0.1 [-0.1, +0.3]; R = 8: interaction +0.1 [-0.2, +0.4], ratio 0.04, depth -0.4 [-0.7, -0.1]

| tagging, ambiguous words | full | 1 × 0 | 1 × 128 | R=2: 2 × 64 / once / 2 × 0 | R=4: 4 × 32 / once / 4 × 0 | R=8: 8 × 16 / once / 8 × 0 |
|---|---|---|---|---|---|---|
| error % | 10.05 | 12.72 | 11.41 | 10.81 / 11.03 / 12.50 | 10.93 / 11.06 / 12.56 | 12.04 / 12.22 / 13.18 |

_tagging, ambiguous words, 5 seeds_: chunking cost +2.7 [+2.3, +3.0]; message gain (1 × 0 − 1 × 128) +1.3 [+1.0, +1.7]; R = 2: interaction +0.2 [-0.1, +0.6], ratio 0.08, depth +0.2 [-0.2, +0.6]; R = 4: interaction +0.1 [-0.1, +0.4], ratio 0.05, depth +0.2 [-0.1, +0.4]; R = 8: interaction +0.2 [-0.1, +0.5], ratio 0.07, depth -0.5 [-0.7, -0.2]

| head selection, all arcs | full | 1 × 0 | 1 × 128 | R=2: 2 × 64 / once / 2 × 0 | R=4: 4 × 32 / once / 4 × 0 | R=8: 8 × 16 / once / 8 × 0 |
|---|---|---|---|---|---|---|
| error % | 11.05 | 15.15 | 13.68 | 12.46 / 12.72 / 14.46 | 12.05 / 12.78 / 14.53 | 13.25 / 13.46 / 14.95 |

_head selection, all arcs, 5 seeds_: chunking cost +4.1 [+3.6, +4.6]; message gain (1 × 0 − 1 × 128) +1.5 [+1.1, +1.8]; R = 2: interaction +0.3 [-0.1, +0.6], ratio 0.07, depth +0.7 [+0.5, +0.9]; R = 4: interaction +0.7 [+0.3, +1.1], ratio 0.18, depth +0.6 [+0.4, +0.9]; R = 8: interaction +0.2 [-0.2, +0.6], ratio 0.05, depth +0.2 [-0.2, +0.6]

| head selection, crossing arcs | full | 1 × 0 | 1 × 128 | R=2: 2 × 64 / once / 2 × 0 | R=4: 4 × 32 / once / 4 × 0 | R=8: 8 × 16 / once / 8 × 0 |
|---|---|---|---|---|---|---|
| error % | 14.83 | 21.72 | 19.25 | 17.34 / 17.52 / 20.60 | 16.46 / 17.47 / 20.63 | 18.30 / 18.45 / 21.29 |

_head selection, crossing arcs, 5 seeds_: chunking cost +6.9 [+6.3, +7.5]; message gain (1 × 0 − 1 × 128) +2.5 [+2.1, +2.9]; R = 2: interaction +0.2 [-0.2, +0.6], ratio 0.03, depth +1.1 [+0.9, +1.4]; R = 4: interaction +1.0 [+0.5, +1.5], ratio 0.15, depth +1.1 [+0.6, +1.6]; R = 8: interaction +0.2 [-0.6, +0.9], ratio 0.02, depth +0.4 [+0.2, +0.7]


## Predictions (from PREREG_tagging.md), checked

- Blocks of 2: (1) chunking cost +3.7 [+3.5, +3.9], message gain +2.4 [+2.1, +2.8]; (2) R = 4 interaction +0.3 [-0.1, +0.7] (prediction: CI includes 0); (3) ratio 0.07 vs head selection 0.15 (prediction: below 0.07).
- Blocks of 4: (1) chunking cost +1.9 [+1.6, +2.1], message gain +0.9 [+0.6, +1.2]; (2) R = 4 interaction +0.1 [-0.1, +0.3] (prediction: CI includes 0); (3) ratio 0.05 vs head selection 0.18 (prediction: below 0.09).

## Ratio difference (added after the first report, 2026-11-25)

Prediction 3 compares point ratios. Seed bootstrap (10,000 resamples, seeds resampled separately per config) of head-selection ratio − tagging ratio at R = 4:
- Blocks of 2: +0.076 [-0.013, +0.167], share of resamples ≤ 0: 0.050
- Blocks of 4: +0.134 [+0.025, +0.245], share of resamples ≤ 0: 0.006
