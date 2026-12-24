# Pointer chasing v2: a round threshold the bits cannot buy back

Status: pilot run 2026-11-17 (FINDINGS §12, REPORT_pointer2.md): step holds at k ≤ 3, k = 4 not learned end to end. Replaces the framing of FINDINGS §7, where the
prediction failed because 24 bits held a chunk's whole table, so one exchange plus local depth
answered every k.

## Goal

Make bits binding so that communication complexity predicts how many rounds each k needs, then
test whether learned chunked models reach that threshold, and whether the same bits sent in
fewer rounds fail.

Theory anchor: two-party pointer chasing (Nisan & Wigderson 1993; tight bounds in
arXiv 2507.08919; unlimited interaction in arXiv 2508.19158). With enough rounds, O(k log n)
bits suffice. With one round fewer, any protocol needs about n bits.

Closest prior work (read 2026-11-17, RELATED_WORK.md): Sanford, Hsu & Telgarsky 2024 show that
one transformer needs only about log2 k layers for k-hop lookups (pointer doubling), and trained
models match that threshold. So "learned models obey the predicted threshold" is not new by
itself. The new claim is the contrast: **across a b-bit cut, doubling is impossible** (it needs
f_A∘f_B, which no side can form without about n bits), so rounds must grow linearly in k, while
depth inside one model grows only with log k. The main figure needs both curves.

## Task

- Two chunks, A and B. A holds f_A: [n] → [n], B holds f_B: [n] → [n], each written as n tokens
  (position i holds f(i)), plus role tokens. A also holds the start v0 and the hop count k.
- v1 = f_A(v0) (local to A), v2 = f_B(v1), v3 = f_A(v2), … alternating.
- Answer: v_k, an n-way classification **read from chunk A's final state only**. The decoder
  sees nothing of B except what crossed in messages, so the bit budget is exact. This removes
  the COMMUNICATION.md caveat for this task.
- k ∈ {1, …, 6}, mixed in one training set. k = 1 needs no communication (sanity row).
- n = 32 in the main run (pointer = 5 bits, table = 160 bits); n = 16 in the pilot (4 / 64).

## Predicted threshold

Implemented timing (bidir/pointer2.py): 8 layers in R blocks; after every block both chunks send
b bits, and exchange R comes after the last block, so B's last message reaches A's readout.

- v_j is computed in block j (at A for odd j, at B for even j) from the pointer received in
  exchange j − 1, and an even k needs exchange k to bring v_k to A. Both give **R*(k) = k** with
  b ≥ log2 n (k = 1: R ≥ 1, no bits needed). In the grid R ∈ {1, 2, 4, 8}: R = 1, 2, 4, 4 for
  k = 1–4. (An earlier draft counted messages only and gave k − 1 for odd k; with depth tied to
  rounds the block that computes v_k must exist, hence k.)
- With R < k, a chunk must send roughly its whole table: n log2 n = 160 bits at n = 32. In the
  grid R·b ≤ 40 (b = 5) or 64 (b = 8), so the prediction is a sharp step at R = k.
- With b < log2 n, a pointer does not fit in one exchange: failure for k ≥ 2.

`protocol_ok` in bidir/pointer2.py encodes this table; tests/test_pointer2.py checks it.

## Grid (main run, n = 32)

| factor | values |
|---|---|
| rounds R | 1, 2, 3, 4, 6, 8 |
| bits per round b | 3, 5, 8, 16 |
| controls | R passes with all R·b bits sent once (matched bits and passes); R × 0 (depth only) |
| reference | full model (one encoder over A+B) at depth 2, 3, 4, 5, 6 (the log k curve, as in Sanford et al.), and b = 160 at R = 1 (table broadcast) |
| encoder | small transformer per chunk (d = 128; depth fixed across R, below) and BiLSTM |
| seeds | 3 (pilot 2) |

Transformer depth must be fixed across R, as in §5: 8 layers in every model, a message after
every 8/R layers, so R ∈ {1, 2, 4, 8}. Use separate passes for R = 3 and 6 only if needed.

## Learnability (the main risk)

v1 failed here before the bits mattered: pure k-hop training never learned, 8 × 3 relays never
learned, and the full BiLSTM reached only 78% train accuracy at k = 3.

- Curriculum over k: start with k ≤ 2. Add k + 1 when dev accuracy on the current maximum k
  reaches 0.9, and keep sampling earlier k.
- Transformer first, since attention does lookups natively; BiLSTM as the second encoder.
- Sign bits through the straight-through estimator as in channel.py. Optional warm-up with tanh
  messages for the first epochs, annealed to sign. Report whether it was needed.
- Ablation only, not the main claim: an auxiliary loss for v_i at the chunk that computes it.
  It teaches the protocol, so it shows learnability, not emergence.
- Success criterion before the main grid: at n = 16, the full model ≥ 95% at every k, and some
  chunked model at R ≥ R*(k) ≥ 90% at k ≤ 4.

## Measurements

- Accuracy per k against R at each b, with the predicted R*(k) marked.
- Matched-budget comparison at each k: (R*(k) × b) vs (R*(k) passes, R*(k)·b bits once). Seed
  CIs (Welch) as in REPORT_rounds.md.
- Step test: accuracy at R*(k) − 1 vs R*(k) at the same b. The prediction says chance (1/n)
  vs high.
- Bits test: at R ≥ R*(k), accuracy against b, with predicted knee at b = log n.
- Probe (reuse bidir/analysis.py): does round r's message decode the pointer v_r? This is the
  learned-protocol figure.

## Tests

1. The generator's hand-coded protocol hits 100% exactly at R*(k), b = log n.
2. With 0 bits, A's states do not change when f_B changes (no leak).
3. The decoder input is A's states only (shape and gradient check: no gradient reaches B except
   through messages).
4. The message budget is exactly b sign bits per round per chunk.

## Cost and plan

1. Time one pilot run before the grid. Old v1 BiLSTM runs took up to 2.4 h, so a smaller train
   set (~50k examples), tiny encoder and early stopping are needed.
2. Pilot (n = 16, k ≤ 4, R ∈ {1, 2, 4}, b ∈ {4, 8}, plus once and × 0 controls, transformer,
   2 seeds): target under 6 h.
3. Main grid only if the pilot meets the success criterion. Estimate after timing the pilot.

## Outcomes

- Step at R*(k), and once fails at matched bits: theory anchor for the paper. The "rounds beat
  bits" claim gets a predicted, not just observed, threshold.
- Learned models need more than R*(k): report the gap between optimal and learned protocols.
- Nothing learns k ≥ 3 even at R ≫ R*: learnability limit; keep §7-style honesty and do not
  claim the theory link.
