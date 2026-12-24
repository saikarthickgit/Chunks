# Pointer chasing v2: rounds across a bit cut vs depth inside one model

n = 16 (pointer = 4 bits, table = 64 bits), hops k = 1–6 mixed with a curriculum, answer read from chunk A only. Test accuracy % (chance 6.2%), mean over seeds [min, max]. Predicted threshold for the chunked model: R ≥ k (b ≥ log2 n); in the grid the smallest such R is 1, 2, 4, 4, 8, 8 for k = 1–6. *once* = all R·b bits in exchange 1; *b = 0* = no messages. Code: `bidir/pointer2.py`.

| model | seeds | k = 1 | k = 2 | k = 3 | k = 4 | k = 5 | k = 6 | largest k reached by the curriculum | steps |
|---|---|---|---|---|---|---|---|---|---|
| R8_b8_once | 2 | 100.0 [100.0, 100.0] ✓ | 18.9 [18.7, 19.2] ✓ | 6.8 [6.1, 7.5] ✓ | 19.4 [18.7, 20.1] ✓ | 6.6 [6.5, 6.6] ✓ | 19.7 [19.6, 19.9] ✓ | 2, 2 | 100000, 100000 |
| R8_b16_once | 2 | 100.0 [100.0, 100.0] ✓ | 19.3 [18.7, 19.9] ✓ | 6.8 [6.7, 6.9] ✓ | 18.9 [18.6, 19.2] ✓ | 6.4 [6.2, 6.5] ✓ | 20.0 [19.7, 20.3] ✓ | 2, 2 | 100000, 100000 |
| R8_b32_once | 2 | 100.0 [100.0, 100.0] ✓ | 19.2 [19.0, 19.4] ✓ | 6.4 [6.3, 6.5] ✓ | 19.7 [19.5, 19.8] ✓ | 6.7 [6.5, 6.8] ✓ | 19.4 [19.4, 19.5] ✓ | 2, 2 | 100000, 100000 |
| R8_b8_once_tab | 2 | 100.0 [100.0, 100.0] ✓ | 93.2 [90.4, 96.1] ✓ | 55.3 [20.6, 90.0] ✓ | 44.0 [6.5, 81.6] ✓ | 21.1 [20.5, 21.7] ✓ | 7.0 [6.7, 7.3] ✓ | 4, 3 | 100000, 100000 |
| R8_b16_once_tab | 2 | 100.0 [100.0, 100.0] ✓ | 99.2 [99.2, 99.3] ✓ | 98.9 [98.6, 99.2] ✓ | 95.5 [93.2, 97.8] ✓ | 94.5 [91.5, 97.5] ✓ | 64.0 [31.7, 96.3] ✓ | 6, 6 | 100000, 100000 |
| R8_b32_once_tab | 2 | 100.0 [100.0, 100.0] ✓ | 99.6 [99.6, 99.7] ✓ | 99.3 [99.0, 99.5] ✓ | 98.2 [97.4, 99.0] ✓ | 96.9 [95.0, 98.9] ✓ | 64.5 [30.6, 98.4] ✓ | 6, 6 | 100000, 67000 |

✓ = the hand-coded protocol solves this cell (R ≥ k with b ≥ log2 n, or one exchange of at least the table, 64 bits).
