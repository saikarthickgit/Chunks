# Bi_direction: findings across all experiments

Hand-written overview (2026-10-29). Every number is copied from a generated report named in its
section; rebuild those with `./run_all.sh` (cached runs are skipped). UD English EWT unless
stated; head selection = unlabeled attachment (UAS); edge = edge existence with hard negatives.

## 1. Split readers (REPORT.md, REPORT_hard.md, REPORT_repair.md, REPORT_long.md, REPORT_bench.md)

Reading each half of the sentence in one direction, joined by a seam note, does not replace a
BiLSTM on real dependency structure.

- Edge existence, random negatives: split + seam 93.1 vs full BiLSTM 94.9 (−1.8 [−2.0, −1.6]).
  On hard negatives the gap is −4.0 [−4.3, −3.8] (88.3 vs 92.3), no better than a backward LSTM
  alone (−0.2 [−0.5, +0.1]).
- A smaller BiLSTM (90 units each way, about one 128-unit pass of LSTM FLOPs) loses only
  −0.5 [−0.6, −0.4] on hard negatives, so the split's cost is not explained by compute.
- On generated "which bank?" sentences, a design is right exactly when a state the classifier
  sees has read the clue: 42 of 42 cells match the prediction (REPORT.md, test 10).
- Repairs: a ±2-word window raises split + seam from 88.4 to 89.2 on hard edges; a BiLSTM inside
  each of 2 chunks reaches 90.7; full BiLSTM 92.3 (REPORT_repair.md).
- Speed: on the RTX 4090 with the fused kernel, 2 chunks + notes take 1.58 ms vs 2.61 ms for
  the full BiLSTM on a 1,024-word document, at 88.20 vs 89.37 IMDB accuracy (REPORT_long.md).

## 2. Bits across a seam on tasks with a known cost (REPORT_comm.md)

On synthetic tasks the measured knee (smallest message closing 95% of the gap) tracks the
predicted communication cost: clue 1 → 1 bit, index4 4 → 6, index8 8 → 12, index16 16 → 32
(index16 reaches only 84.7 at 32 bits vs 99.7 for the full BiLSTM). For UPOS no message size
helps (87.2 at 0 bits and at 32 bits).

## 3. How much must cross a chunk boundary on real tasks (REPORT_channel.md)

One BiLSTM inside each chunk; chunks broadcast d sign bits each.

- Bits matter only for small chunks. Head selection: blocks of 2 go 80.1 (0 bits) → 85.2
  (64 bits); blocks of 4 84.9 → 86.4; two halves and blocks of 16 do not improve; full 89.3.
  The channel saturates at 16–64 bits.
- Format barely matters at equal size: 16 sign bits 86.4, 16 float32 numbers 86.7 (blocks of 4).
- The same arc is more accurate when a grid shift puts it inside a chunk: +1.2 to +3.5 points
  with no message (shifted-grid switchers, 95% CIs above zero).
- Adaptive requests: the learned router asks 8.00× more often for words whose arc crosses
  (rate 0.05), but on head selection no request policy beats a 16-bit broadcast (86.4). On edge
  existence the learned router at 40% (92.3) beats near-boundary (92.0), random (91.5) and the
  64-bit broadcast (91.8).

## 4. Why crossing arcs fail (REPORT_diagnose.md)

Decomposition of crossing-arc errors (head selection, blocks of 2 and 4):

- Use: a stronger decoder re-trained on the frozen features never does meaningfully better
  than joint training (E0 − E1 is at most +0.1, and mostly negative), so received information
  is not left unused.
- Selection: supervising the sender to report which of its words link outside makes errors
  worse (blocks of 2, 4 bits: −2.3 [−2.7, −1.9]), although the probe shows those messages carry
  the outside-link information better (F1 0.710 vs 0.586 at 1 bit).
- Capacity: float requests help only over very small messages; at blocks of 2 and 64 bits the
  jointly trained base model (17.8) is already at the float-request level (18.1 with the
  stronger decoder).
- What remains is a one-round limit: at blocks of 2, 64 bits still leave crossing-arc error at
  17.8 vs 12.3 for the full BiLSTM.

## 5. Rounds or bandwidth (REPORT_rounds.md, REPORT_pt_checks.md)

Every chunk sends 128 sign bits, split over R rounds; after each of R passes, a chunk re-reads
itself with what it received. Controls: the same R passes with all 128 bits sent once, and the
same R passes with no communication. 5 seeds for the BiLSTM and transformer runs (EWT, GUM, German,
edge) and RoBERTa on EWT; 3 for RoBERTa/XLM-R on German.

- BiLSTM: an inverted U, best at 4 × 32 at every block size. Crossing-arc error, head
  selection, EWT:

  | blocks of | 1 × 128 | 2 × 64 | 4 × 32 | 8 × 16 | full BiLSTM |
  |---|---|---|---|---|---|
  | 2 | 17.5 | 14.4 | 13.7 | 15.2 | 12.4 |
  | 4 | 19.2 | 17.3 | 16.5 | 18.3 | 14.8 |
  | 8 | 22.5 | 20.7 | 20.1 | 21.3 | 18.1 |
  | 16 | 28.4 | 25.5 | 25.0 | 26.6 | 21.7 |

  At blocks of 2, four rounds close most of the one-round residual of section 4 (13.7 vs 12.4).
- Interaction, with bits and passes matched (once − R × 128/R, crossing arcs): significant at
  blocks of 2 for every R (+1.0, +1.5, +1.2 for R = 2, 4, 8); at blocks of 4 only for R = 4 (+1.0);
  at blocks of 8 only for R = 8 and only in the sentence bootstrap (+0.7 [+0.2, +1.2]; R = 4 is
  +0.3 [−0.1, +0.7], which had been +0.9 with 3 seeds); none at blocks of 16, where depth alone
  helps more (+2.9 at R = 2).
- Transformer (8 layers in every model, attention only inside a chunk, a message after every
  8/R layers, so rounds add no depth): no inverted U; more rounds keep helping at small blocks.

  | blocks of | 1 × 128 | 2 × 64 | 4 × 32 | 8 × 16 | full transformer |
  |---|---|---|---|---|---|
  | 2 | 18.4 | 16.9 | 16.0 | 15.5 | 12.6 |
  | 4 | 20.3 | 19.2 | 18.9 | 18.9 | 15.1 |
  | 8 | 23.0 | 22.6 | 22.5 | 22.4 | 18.3 |
  | 16 | 26.5 | 26.2 | 26.2 | 26.7 | 22.4 |

  Interaction at blocks of 2: +1.1, +2.1, +3.2 for R = 2, 4, 8 (8 × 16: +3.2 [+2.9, +3.6]); at
  blocks of 4: +1.0, +1.5, +1.6. At blocks of 8 and 16 messages do nothing (1 × 128 vs 1 × 0:
  23.0 vs 22.9; 26.5 vs 26.2) and no interaction is significantly positive (blocks of 8, R = 2:
  −0.5 [−0.9, −0.1]).
- Pretrained encoder (RoBERTa-base fine-tuned with attention only inside the chunk, a message
  after every 12/R layers, 12 layers in every model; 5 seeds; rerun after the position-id leak in
  COMMUNICATION.md was fixed): the effect survives pretraining and, unlike the from-scratch models,
  reaches large blocks, but at R = 4 only.

  | blocks of | 1 × 128 | 2 × 64 | 4 × 32 | full RoBERTa |
  |---|---|---|---|---|
  | 2 | 18.1 | 17.1 | 14.0 | 5.5 |
  | 4 | 16.3 | 15.2 | 14.3 | 6.3 |
  | 8 | 16.6 | 16.3 | 15.6 | 7.5 |
  | 16 | 18.7 | 17.9 | 17.2 | 8.7 |

  Interaction at R = 4 (once − 4 × 32, crossing arcs): +3.3 [+2.9, +3.6] at blocks of 2,
  +2.2 [+1.9, +2.5] at 4, +0.7 [+0.3, +1.0] at 8, +1.2 [+0.6, +1.7] at 16. At R = 2 it is
  −0.5 [−0.8, −0.3] at blocks of 2, +0.6 [+0.4, +0.9] at 4, and not significant at 8 or 16. Chunking
  costs a pretrained model far more than it costs the from-scratch models (crossing-arc error 21.6
  with no messages vs 5.5 for the full model at blocks of 2), and four rounds close less than half
  of that gap (21.6 → 14.0; 128 bits in one round reach 18.1).
  German GSD with XLM-RoBERTa-base (3 seeds) replicates it: 4 × 32 vs once +2.2 [+1.8, +2.6] at
  blocks of 2 and +2.4 [+1.9, +2.9] at blocks of 4 (crossing-arc error 18.4 vs 20.6 once and 11.7
  for the full model at blocks of 2). The leaky runs had shown +4.4 at blocks of 2, so that larger
  figure should not be quoted; with 3 seeds, the fix and seed noise cannot be separated.
- Pre-submission checks on the pretrained result (REPORT_pt_checks.md; EWT, 5 seeds):
  - Learning rate: the R = 4 interaction is positive at encoder learning rates 1e-5, 2e-5, 5e-5:
    +2.7, +3.3, +3.0 at blocks of 2 and +1.0, +2.2, +2.2 at blocks of 4. All three models pick 2e-5
    on dev, except 1 × 128 at blocks of 2, which picks 1e-5 (the edge of the grid).
  - Seeds: the sentence-bootstrap CIs leave out seed variation, and it matters. One once model at
    blocks of 2 failed outright (seed 4: 21.4, like no messages at 21.6), so the gain is +2.2 rather
    than +3.3 without that seed (+1.9 rather than +2.2 at blocks of 4). The gain is positive within
    every seed, and UAS ranges do not overlap (blocks of 2: 87.3–88.7 vs 81.9–86.6; blocks of 4:
    89.4–90.3 vs 88.1–89.3). Part of what repeated exchange buys may be easier training rather than
    more information; this was not separated.
  - Receiver: CommNet's mean channel at the same bits gains little from rounds (crossing-arc error
    19.2 vs 19.7 once at blocks of 2; 16.7 vs 16.8 at blocks of 4), so the effect needs the attention
    receiver.
  - Bottleneck tokens (after Nagrani et al., not budget-limited): 21.8 vs 21.6 with no messages at
    blocks of 2, 17.1 vs 17.9 at blocks of 4, with 4 × 32 at 14.0 and 14.3. This adaptation is untuned
    and its failure undiagnosed, so it is not evidence against iterative methods. No competitive
    iterative baseline has been compared yet.
- What extra rounds fix (BiLSTM, per-pass decoders, blocks of 2, pass 1 → pass 8): arcs two or
  more chunks apart +15.9 [+14.8, +17.0] with messages vs +3.2 [+2.5, +3.9] for the same passes
  without; arcs of length ≥ 6 +18.1 vs +2.4. At blocks of 8 and 16 messages and depth fix about
  the same. Each pass both fixes and breaks many arcs (blocks of 2: 4.8–9.6% of crossing arcs
  fixed and 3.8–5.6% broken per pass), so the net gain is a small difference of large flows.
- Replication (BiLSTM, interaction on crossing items at blocks of 2, R = 4): EWT +1.5
  [+1.2, +1.8], UD English GUM +1.4 [+1.1, +1.7], UD German GSD +1.8 [+1.5, +2.1], edge
  existence +1.5 [+1.3, +1.7]. 4 × 32 is best at blocks of 2 in all four (German: 15.8 vs 15.1
  for the full BiLSTM). At blocks of 4 German shows the weakest effect (R = 4: +0.7 [+0.3, +1.1];
  R = 8: +0.6 [+0.2, +1.0]), and 4 × 32 is best (18.0 vs 18.4 for 8 × 16).

## 6. Long documents: coreference (REPORT_coref.md)

Antecedent selection on UD English GUM with gold mentions; one input = one whole document
(test: 26 documents, median 937 words); chunks of 64 or 256 words; 128 bits per chunk; 3 seeds;
95% CIs from a document bootstrap. Error % on anaphors whose antecedent lies in another chunk:

| chunk | 1 × 0 | 1 × 128 | 4 × 32 | 4 passes, 128 once | 4 × 0 | full BiLSTM |
|---|---|---|---|---|---|---|
| 64 | 54.0 | 56.8 | 63.9 | 63.4 | 60.7 | 51.1 |
| 256 | 61.6 | 65.0 | 71.8 | 73.2 | 70.4 | 58.9 |

- Negative result. Chunking costs about 3 points (54.0 vs 51.1; 61.6 vs 58.9), messages do not
  help (1 × 128 is worse than 1 × 0), and rounds add nothing beyond depth: the interaction is
  −0.4 [−1.4, +0.6] (64) and +1.3 [−0.2, +3.0] (256). Stacking four BiLSTM passes hurts by
  itself (4 × 0 vs 1 × 0: 60.7 vs 54.0), so the multi-pass models start from a worse base.
- The transformer trained from scratch on 165 documents is far weaker than the BiLSTM (full model
  67.8 vs 51.1 on crossing anaphors), so its coreference numbers do not test rounds.

## 7. Synthetic multi-hop pointer chasing (REPORT_pointer.md)

A random permutation of 8 symbols is spread over 4 chunks (2 key→value pairs each); the query
chunk asks for f^k(s0), k = 1–4 mixed in one training set; every chunk sends 24 sign bits in
total; BiLSTM; 3 seeds. Test accuracy % (chance 12.5%; answering s0 gives 25–37%):

| hops k | full BiLSTM | 0 bits | 1 × 24 | 2 × 12 | 4 × 6 | 8 × 3 | 8 passes, 24 once |
|---|---|---|---|---|---|---|---|
| 1 | 100.0 | 12.2 | 54.7 | 100.0 | 98.3 | 19.4 | 99.9 |
| 2 | 91.1 | 25.2 | 27.9 | 27.5 | 61.2 | 20.1 | 95.3 |
| 3 | 60.0 | 25.1 | 23.7 | 26.5 | 30.0 | 19.0 | 60.8 |
| 4 | 43.4 | 36.7 | 35.5 | 34.4 | 35.3 | 22.8 | 38.5 |

- The prediction that the best number of rounds tracks the number of hops is not supported, and
  the prediction itself was wrong: it assumed one lookup per round, but 24 bits carry a chunk's
  whole 12-bit table, so one exchange followed by enough local depth can answer any k. The
  control that does exactly that (8 passes, all 24 bits after pass 1) is best at k = 2 (95.3,
  above the full BiLSTM's 91.1), while splitting the same bits into rounds is worse (4 × 6: 61.2;
  2 × 12: 27.5).
- Below the table size, rounds are not learned: 8 × 3 bits (a relay would need only 3 bits per
  round) stays at or below chance for every k.
- k = 3–4 are hard to fit even for the full BiLSTM (train accuracy 78.1 and 53.2), so the
  task measures learnability as much as communication.

## 8. Checks done on 2026-10-29, repeated 2026-10-31

- All 19 tests pass (added: transformer and pretrained chunks stay local and messages cross; the
  pretrained test caught leaks through </s> and through absolute position ids, and another checks
  the 128-bit budget); all reports
  rebuild from cached results with identical numbers, and every decimal in this file was checked
  by script against the report its section names.
  Fixed: a non-deterministic row order in REPORT.md's speed tables, and the column label
  "arcs" → "pairs" in REPORT_rounds.md's edge tables, and a "best R" column in REPORT_pointer.md
  that counted the 0-bit model as R = 0.
- Six saved checkpoints (diagnose and rounds) reload under the current `channel.py` and give the
  same test accuracy to five decimals.
- Identical settings trained in separate experiments agree within 0.1–0.3 UAS (e.g. full BiLSTM
  89.25 / 89.15 / 89.18; 2 × 64 bits at blocks of 2: 87.36 / 87.45). One exception: 64 bits,
  one round, blocks of 2 gives 85.18 (channel) vs 84.65 (diagnose). Runs that share a process
  (`--threads`) share the global RNG, so a seed does not fix results exactly; treat differences
  under about 0.5 UAS between separately trained runs as noise.
- `run_all.sh` now also runs comm, longdoc and repair (which were missing), with the repair
  timings guarded so a re-run does not overwrite them.

## 9. Limits

One pretrained encoder (RoBERTa-base, at most 15 fine-tuning epochs; R ≤ 4 because 12 layers do
not split into 8 rounds); two languages (English EWT and GUM, German GSD); 5 seeds in section 5 except German with XLM-R (3); per-pass transition
analysis on EWT only; the split-reader designs in section 1 are reconstructions of the
original Token_3 setup, so their numbers are not expected to match the earlier table. The decoder
compares word states across chunks with no bit limit, so the budget limits what a word's state knows
about other chunks, not all cross-chunk computation (COMMUNICATION.md). Related work was checked from
abstracts and is not exhaustive (RELATED_WORK.md).

## 10. Pre-submission controls, 2026-11-15 (REPORT_p0.md, REPORT_rounds.md)

BiLSTM, head selection, EWT, 5 seeds, R = 4; crossing-arc error; effects with sentence-bootstrap
and seed-level (Welch, over seeds) 95% intervals.

- Budget-limited decoder (a dependent scores a head in another chunk from the head chunk's
  messages, slot and chunk index only, so the whole parse respects the 128-bit budget at
  inference). The effect gets larger, not smaller:

  | blocks of | 1 × 0 | 1 × 128 | 4 passes, 128 once | 4 × 32 | 4 × 0 | interaction once − 4×32 |
  |---|---|---|---|---|---|---|
  | 2 | 61.3 | 20.2 | 18.5 | 14.0 | 61.2 | +4.5 [+3.8, +5.1] |
  | 4 | 64.6 | 21.7 | 20.6 | 18.5 | 64.5 | +2.1 [+1.4, +2.7] |

  (seed-level intervals; standard decoder +1.5 and +1.0). With no bits the crossing error is
  61.3 (position only), and depth alone does nothing (+0.1, +0.0). At blocks of 2, 4 × 32 under
  the strict budget (14.0) is close to the unlimited-decoder 4 × 32 (13.7) and the full BiLSTM
  (12.4). Shuffling messages at test raises the error to 78.2 (4 × 32), so the models depend on
  message content. The 4 × 32 models reached their best dev epoch at 70–77 of the 80-epoch cap.
- Shuffled messages (trained and tested with another sentence's messages, standard decoder): every
  message model falls to the no-message level (blocks of 2: 4 × 32 22.7, once 23.0, 4 × 0 22.6),
  and the interaction nearly vanishes: +0.3 [−0.1, +0.7] at blocks of 2 (bootstrap +0.3
  [+0.1, +0.6]), −0.2 [−0.6, +0.1] at blocks of 4, against +1.5 and +1.0 with real messages. At
  most about a fifth of the blocks-of-2 gain could be optimisation; the rest needs information
  about the sentence.
- Message entropy (Chow–Liu tree upper bound on a chunk's joint 128 bits, saved R × 128/R models):
  102.8 (blocks of 2), 104.6 (4), 109.5 (8), 108.6 (16) bits for 4 × 32; each round's 32 bits carry
  about 25–29.
- Seed-level intervals for the R = 4 interaction (REPORT_rounds.md): BiLSTM +1.5 [+1.1, +1.9],
  +1.0 [+0.5, +1.5] at blocks of 2, 4; transformer (5 seeds) +2.1 [+1.6, +2.7], +1.5 [+1.0, +2.0];
  RoBERTa +3.3 [+0.4, +6.1] (blocks of 2, all 5 seeds incl. the failed one; +2.2 without it) and
  +2.2 [+0.9, +3.4] (blocks of 4). At blocks of 8 and 16 (BiLSTM, transformer; 5 seeds) the seed-level intervals cross zero.
- Float messages (TarMAC-style: same attention receiver and passes, d float32 numbers per round,
  not budget-limited; standard decoder). Crossing-arc error:

  | blocks of | 1 × 128 floats | 4 passes, 128 floats once | 4 × 32 floats | 4 × 128 floats | 4 × 32 sign bits |
  |---|---|---|---|---|---|
  | 2 | 16.8 | 14.8 | 13.2 | 13.3 | 13.7 |
  | 4 | 19.0 | 17.9 | 16.5 | 16.4 | 16.5 |

  Rounds help floats as much as bits: once − 4 × 128 floats is +1.5 [+1.3, +1.7] at blocks of 2
  and +1.5 [+0.8, +2.2] at blocks of 4 (seed-level). 128 sign bits over four rounds beat 128
  floats (4,096 bits) in one round by +3.1 [+2.6, +3.6] and +2.5 [+1.8, +3.2], and come within
  0.4 [+0.1, +0.7] (blocks of 2) and 0.1 [−0.6, +0.8] (blocks of 4) of four rounds of 128 floats,
  128 times the bits. With floats, 4 × 32 and 4 × 128 are equal, so past this point the number of
  rounds matters and the width of each message does not.
- Novelty (RELATED_WORK.md): TarMAC (Das et al. 2019) already reports that more rounds beat larger
  messages, with float messages and without matched bits or computation. The claim here is the
  matched version; the float baseline above shows the same pattern under matched passes.

## 11. What rounds do: rounds to fix, probes, replies (REPORT_analysis.md, 2026-11-17)

BiLSTM, head selection, EWT; no new training except retrained 1 × 128 and once copies (weights
saved; test UAS within 0.3 of the reported seeds). Every word reads every other chunk's message,
so nothing in the design makes far chunks need more rounds.

- Rounds needed do not track chunk distance. Within blocks of 2 (R = 8), far arcs gain most
  from messages (late fixes, messages vs depth: 15.85 vs 12.23 at chunk distance 1, 38.73 vs
  20.15 at 3). But the same arcs (crossing even at blocks of 16), length 11–20, sit 7.7 chunks
  apart at blocks of 2 and 1.0 at blocks of 16, and late fixes with messages stay flat (29.79 /
  27.89 / 26.42 / 31.44 at blocks of 2 / 4 / 8 / 16) while late fixes from depth alone rise
  (11.50 → 32.84); error after pass 8 is about the same (37.2 / 38.8 / 36.7 / 34.1). Rounds
  substitute for in-chunk context: the later passes fix the same arcs either way, by messages
  when the context is outside the chunk and by re-reading when it is inside.
- Rounds specialise (linear probes on a chunk's bits, blocks of 2, 4 × 32): round 1 carries
  word content (UPOS of the first word 0.788, majority 0.161) and later rounds structure: AUC for
  "has a word whose head is outside" 0.801 → 0.889 and "holds the root" 0.770 → 0.892 from round
  1 to 4, while UPOS falls to 0.573. The same 128 bits carry more structure split over four
  rounds than sent once (1 × 128: outside head 0.866, root 0.836, head to the left 0.812; 4 × 32
  all rounds: 0.925, 0.915, 0.904) at similar UPOS (0.975 vs 0.964). Blocks of 4 show the same
  pattern.
- Later rounds reply: when every chunk receives another sentence's messages, 0.0% of round-1
  bits change (check) and 8.6 / 18.1 / 24.4% of rounds 2–4 (blocks of 2, 4 × 32); 10.7 / 13.5 /
  18.8% at blocks of 4.
- Chunk crossings on the head path (section D): the pointer-chasing analogue, the number of arcs
  on a dependent's head path that cross a chunk boundary, is not supported as a predictor once
  tree depth and sentence length are controlled. Without those controls it looks positive (late
  fixes, messages − depth, per extra path crossing: +1.30 [+0.85, +1.75] at blocks of 2, R = 8); with
  them it is +0.95 [−0.98, +3.04] at blocks of 2 and +0.57 [−1.06, +2.28] at blocks of 4, R = 8.
  Path crossings and tree depth are strongly collinear, so the test has little power either way.
  Arc length stays the strongest predictor of message-specific late fixes (+4.88 [+3.64, +6.15] per
  unit of log length, blocks of 2, R = 8).
- Implication for the "rounds = chunk distance" idea: not supported, so not a claim. The
  supported claim is that repeated exchange replaces in-chunk depth and the protocol moves from
  content to structure across rounds.

## 12. Pointer chasing v2: a round step that matched bits cannot buy back (REPORT_pointer2.md, 2026-11-17)

Pilot of POINTER_V2_SPEC.md: two chunks A and B hold random functions f_A, f_B on n = 32 values
(pointer = 5 bits, table = 160 bits); the answer v_k (k = 1–4 alternating hops, curriculum) is read
from A only, so only message bits cross. Transformer, 8 layers in R blocks, b = 5 sign bits per
chunk per exchange, 2 seeds, 20k steps. Hand-coded protocols solve a cell iff R ≥ k.

- The step holds where models learn: at k = 3, 4 × 5 bits gets 98.8% and 8 × 5 bits 99.8%; the
  same bits sent in one exchange at the same depth get 3.3% (both), at chance (3.1%). At k = 2,
  1 round gets 6.0%. Zero bits gives chance at every k ≥ 2 (3.0 / 2.9 / 3.1%).
- At the exact threshold learning is weak: 2 rounds at k = 2 reach 22.3% (protocol fits with no
  slack); 4 and 8 rounds reach 99.9 / 100.0%.
- k = 4 is never learned by a chunked model: 6.7% (R = 4) and 10.0% (R = 8), flat for over 10k
  steps after k = 4 enters the curriculum, while the full model at depth 8 gets 99.9%.
- Diagnostics (same table): weights tied across rounds do not help (R = 8: 10.0% at k = 4; R = 4
  tied fails already at k = 3, 11.6%); an auxiliary loss decoding v_r from each round's message
  lifts k = 4 to 50.9% [49.7, 52.0], still climbing slowly at 20k steps. So the k = 4 failure is
  an optimisation limit of end-to-end training, not a bit limit; it is not a claim either way.
- Full model against depth (the Sanford et al. log k curve) is seed-unstable: depth 2 learns
  k = 3 in one of two seeds (56.6% [15.5, 97.8]), depth 4 learns k = 4 in one of two
  (51.2% [3.3, 99.0]), depth 8 in both. The linear-rounds vs log-depth contrast is therefore not
  shown yet; with k ≤ 3 the two predictions are too close to separate.
- Claim supported: on a task where communication complexity predicts it, rounds cannot be
  replaced by the same bits sent at once (k = 2, 3). Not supported yet: the threshold at k = 4 and
  the contrast with in-model depth.

## 13. Bits-per-round law: rejected; the best R is 4 at every budget (REPORT_law.md, 2026-11-18)

BiLSTM, EWT, seeds 0–2, total budget B ∈ {64, 128, 256} bits per chunk split over R ∈ {1, 2, 4, 8,
16} rounds. Prediction written before running: best R ≈ B / 32 (2, 4, 8). Alternative: best R = 4
whatever the budget.

- The alternative wins. Best R = 4 at all three budgets and both block sizes. Blocks of 2:
  crossing error 13.9 / 13.6 / 14.0 at R = 4 for B = 64 / 128 / 256; R = 8 is worse at every budget
  (+1.8 [+0.3, +3.2], +1.5 [+0.9, +2.1], +1.2 [+0.5, +1.9]). Blocks of 4: 16.9 / 16.4 / 16.5, R = 8 worse
  by +0.8 [+0.1, +1.5], +2.0 [+0.5, +3.6], +1.4 [+0.3, +2.6].
- The budget barely matters at fixed R: blocks of 2, R = 1 gives 17.6 / 17.7 / 17.7 and R = 2 gives
  14.4 / 14.3 / 14.3 for B = 64 / 128 / 256. So 16 bits × 4 rounds is as good as 64 bits × 4. On
  parsing the useful width per round is at most 16 bits, and the number of rounds, not the bits,
  sets the error. This strengthens §5's "rounds beat bandwidth": quadrupling the bits at R = 1
  changes nothing, going from 1 to 4 rounds at 64 bits cuts crossing error from 17.6 to 13.9.
- Why R = 4 and not more is not settled: with B fixed, R = 8 also adds BiLSTM passes, and the
  depth-only controls are flat or rising past R = 4 (blocks of 2: 23.1, 22.4, 22.4, 23.7 for
  R = 1–8), so the drop at R = 8 may be optimisation, not too few bits per round.
- R = 16 did not train (16 stacked passes; UAS about 31–42%), so it is excluded.
- Retract: "b* ≈ 32 bits per round" and "best R ≈ B / 32" (proposed in the plan, never claimed in
  a report).

## 14. Pointer chasing at n = 16, k ≤ 6: rounds scale with hops, depth does not (REPORT_pointer2_n16_k6.md, 2026-11-18)

n = 16 (pointer 4 bits), k = 1–6, 2 seeds, 30k steps, b = 4 bits per round. Chance 6.2%.

- Rounds across the cut: the largest k learned grows with R. R = 2 learns k ≤ 2 (k = 2: 82.4
  [78.5, 86.2]; k = 3: 23.7). R = 4 learns k ≤ 3 (k = 3: 99.5; k = 4: 19.0 [18.3, 19.7]).
  R = 8 learns k ≤ 5 (k = 5: 99.5 [99.1, 99.9]; k = 6: 40.1 [33.8, 46.4]).
- Same bits in one exchange fail beyond k = 1: R4_b4_once and R8_b4_once stay at 6.3–17.7 for
  every k ≥ 2 (k = 5: 7.8 and 7.2). No messages (R8_b0): 6.1–14.1. So the gain is rounds, not
  bits or depth (once and b0 have the same passes as R8).
- Depth inside one model: depth 2 learns k ≤ 3 (k = 4: 37.5 [36.7, 38.3]); depth 3 already learns
  k = 6 (99.5 [99.3, 99.7]), as do depth 4 (99.5) and depth 8 (99.3). Going from k = 3 to k = 6
  needs one more layer in the full model but four more rounds across the cut. This is the
  linear-rounds vs log-depth contrast that §12 could not show at k ≤ 3.
- The learned threshold sits one hop below the hand-coded one: R = 4 fails k = 4 and R = 8 fails
  k = 6, though R ≥ k. The aux loss (decode each hop's pointer from each message) closes most of
  this gap: R8_b4_aux reaches k = 4 / 5 / 6 at 94.0 / 93.5 / 89.3 [87.9, 90.7]. As in §12, the
  boundary cell is an optimisation limit, not a bit limit.
- Claim now supported: across a bit cut, the hops a model can chase grow with rounds (≈ R − 1
  without aux, ≈ R with aux), the same bits sent at once do not help, and a single model with no
  cut needs only depth 3 for k = 6. Caveat: 2 seeds; the depth axis is 2/3/4/8 only.

## 15. Bits cannot buy rounds: the trade-off sweep (REPORT_pointer2_n16_k6.md, 2026-11-18)

Same task as §14 (n = 16, k ≤ 6, 2 seeds, 30k steps). Bits per exchange swept past the table
size (N log2 N = 64 bits). Communication complexity allows trading rounds for bits: one exchange
of the whole table (64 bits) lets A finish any k locally, and R = 2 with 64 bits per round
likewise. Prediction under that view: one exchange of ≥ 64 bits solves every k.

- The trade is never learned. One exchange of 16 / 32 / 64 / 128 / 256 bits stays near chance for
  every k ≥ 2 (k = 2: 10.9, 17.7, 18.6, 19.0, 19.1; k = 3: 6.5–7.1), although 64 bits and more
  are enough in principle. Two rounds of 8 / 16 / 32 / 64 bits learn k = 2 (100.0, 100.0, 100.0,
  99.7) and fail k = 3 (23.0, 23.0, 25.0, 24.8), the 64-bit case included, where the table fits.
- More bits per round fix the boundary cell, never an extra hop. At b = 4, R = 2 gets k = 2 at
  82.4 and R = 4 gets k = 4 at 19.0 (§14); with b = 8 these become 100.0 and 99.9. Beyond that,
  R = 4 fails k = 5 at every width (30.4, 32.4, 33.6 for b = 8 / 16 / 32).
- So for R = 2 and R = 4 with b ≥ 8 the learned rule is exact: largest k = R, whatever the bits
  (up to 4 × the table for R = 2). §14's "one hop below the protocol" was, at R ≤ 4, a width
  effect at b = log2 n, not a round effect. R = 8 at b ≥ 8 was not run.
- Reading: end-to-end training finds the pointer-passing protocol (one hop per round) and not the
  table-sending protocol, even when the second is information-theoretically available. In
  trained networks we could not exchange rounds for bits at any width tried, while the
  communication-complexity bound only says the exchange is expensive (about the whole table).
- Caveats: 2 seeds. The once runs never left the k ≤ 2 curriculum stage, so they trained on
  k ≤ 2 only; their k = 2 failure (≤ 19.1) is the clean evidence, the k ≥ 3 cells are untrained.
  Whether a sender can learn to transmit a 64-bit table at all (a pure autoencoding check) is
  not tested; without it, "not learned" cannot be split into "not found" vs "not representable".

## 16. Budget flatness replicates; best R = 4 replicates for the BiLSTM only (REPORT_law.md, 2026-11-18)

Same grid as §13 (B ∈ {64, 128, 256}, R ∈ {1, 2, 4, 8}, seeds 0–2) on German GSD (BiLSTM, chunks
of 2 and 4 words) and on English EWT with an 8-layer transformer (chunks of 2).

- Budget flatness replicates in all three settings. At fixed R the budget moves crossing error
  little: German, chunks of 2, R = 4: 16.1 / 15.7 / 15.8; chunks of 4, R = 4: 18.2 / 18.2 / 18.0;
  transformer, R = 8: 15.9 / 15.7 / 15.3. Rounds move it more: German chunks of 2 at 64 bits,
  19.1 at R = 1 to 16.1 at R = 4; transformer at 64 bits, 18.3 at R = 1 to 15.9 at R = 8.
- Best R = 4 at every budget for German (both chunk sizes), as for English BiLSTM. Messages beat
  depth alone (German chunks of 2, R = 4: 16.1 with 64 bits vs 22.8 with none).
- Transformer: best R = 8 at 64 and 128 bits and 4 at 256, but R = 4 and R = 8 are not separated
  (15.3 vs 15.3 at 256 bits; best vs R/2 at 64 bits +0.6 [-0.4, +1.6]). So "best R = 4" is a
  BiLSTM result; for the transformer the curve is still falling or flat at R = 8.
- German chunks of 4 has small, mostly non-significant round effects beyond R = 2 (R = 4 vs 8 at
  128 bits: +0.0 [-0.8, +0.8]).
- Claim supported across 2 languages and 2 encoders: the number of rounds, not the bit budget,
  sets crossing error. Not claimed: a universal best R.

## 17. Closing §15: R = 8 at 8 bits, and one exchange taught to send the table (REPORT_pointer2_n16_k6.md, 2026-11-18)

Same task as §14–15 (n = 16, k ≤ 6, 2 seeds, 30k steps).

- R = 8 with 8 bits per round learns every k tested: k = 5 at 100.0, k = 6 at 99.3 [99.2, 99.5]
  (at 4 bits, k = 6 was 40.1). So with b ≥ 8 the rule "largest k = R" holds at R = 2, 4 and is
  consistent at R = 8 (k = 7, 8 not in the task).
- One exchange plus a table loss (decode each entry of the other side's table from the single
  message, cross-entropy per entry): taught to send the table, one exchange starts to work and
  improves with width. k = 2: 62.4 / 85.0 / 92.4 at 64 / 128 / 256 bits (without the loss, §15:
  18.6 / 19.0 / 19.1). k = 3 only at 256 bits, and unstably: 42.2 [24.5, 59.8].
- So the table protocol is representable and partly learnable when taught; §15's failure is that
  plain end-to-end training does not find it. Even taught, it is far worse than rounds at a
  fraction of the bits: 4 rounds of 8 bits (32 bits) solve k ≤ 4 at 99.9, where 256 bits sent at
  once with the table loss reach 92.4 at k = 2 and 9.1 at k = 4.
- Caveats: 2 seeds; the taught runs were still improving at 30k steps (train loss falling), so
  their ceiling is not known; the table loss is supervision the round models never get.

## 18. Real sentences where rounds fix an arc (REPORT_examples.md, 2026-11-19)

EWT test, BiLSTM, chunks of 2 words, 128 bits per chunk, 5 seeds (saved predictions, no new
training). Crossing-arc accuracy averaged over seeds: 4 × 32 86.3%, 4 passes with 128 once 84.8%,
1 × 128 82.5%, 4 passes with no messages 77.4%, full BiLSTM 87.6%.

- Arcs that need communication and that only rounds deliver (4 × 32 right in ≥ 4 of 5 seeds;
  once, 1 × 128 and no messages each right in ≤ 1 of 5): 72 of 18119 crossing arcs. The reverse
  (once and 1 × 128 right, 4 × 32 wrong): 25. The reliably flipped arcs are a small share; most
  of the average gain is spread over arcs that flip in some seeds only.
- A separate effect: 33 arcs that the no-message model and 4 × 32 get right but once gets wrong,
  i.e. one large early message misleads. Example: in "can you | pass this | along to | elizabeth
  to | ensure sanders | is on | board as | well ?", "board" attaches to "ensure" with no messages
  (5/5 seeds) and with 4 × 32 (5/5; already after pass 1 in the 3 seeds with per-pass decoders), but to the main verb "pass" in 4 of 5
  once seeds. This was first listed as a rounds example and is withdrawn as one.
- Typical arcs fixed by rounds attach a word to a distant head instead of a nearer, plausible one:
  in "it is | a cute | little nice | and quiet | library", "it" and "is" attach to "library" (4
  chunks away) with rounds in 5/5 seeds; once picks "nice". In "i faxed | comments to | you on |
  dash .", "dash" attaches to "faxed" (rounds 5/5; once picks "comments").

## 19. Non-chained control: part-of-speech tagging (REPORT_tagging.md, 2026-11-25)

Pre-registered in PREREG_tagging.md before any run. UPOS tagging from words only (the parser's
gold-tag input removed), EWT, BiLSTM, same chunks and 128-bit rounds grid as §5, seeds 0–4.
Purpose: coreference (§6) had no cross-chunk gap for messages to close, so it could not separate
"nothing to recover" from "no chained dependency". Tagging has a real gap and mostly one-hop needs.

- Prediction 1 holds: chunking costs tagging +3.7 [+3.5, +3.9] points of token error at chunks of 2
  and +1.9 [+1.6, +2.1] at chunks of 4; one 128-bit message recovers +2.4 [+2.1, +2.8] and
  +0.9 [+0.6, +1.2].
- Prediction 2 holds: at equal bits and passes, 4 rounds vs one exchange gives +0.3 [-0.1, +0.7]
  (chunks of 2) and +0.1 [-0.1, +0.3] (chunks of 4); head selection on the same seeds gives
  +1.3 [+0.9, +1.6] and +0.7 [+0.3, +1.1] (all arcs). Words seen with more than one tag behave the
  same (+0.3 [-0.2, +0.9], +0.1 [-0.1, +0.4]).
- Prediction 3 holds on point estimates, narrowly at chunks of 2: interaction / chunking cost is
  0.07 for tagging vs 0.15 for head selection (chunks of 2) and 0.05 vs 0.18 (chunks of 4). Seed
  bootstrap of the difference (head selection − tagging): +0.076 [-0.013, +0.167] at chunks of 2
  (not separated), +0.134 [+0.025, +0.245] at chunks of 4.
- Reading: tagging shows that a task can have a real cross-chunk gap that one message closes,
  with no reliable round gain on top. Supports "rounds pay where cross-chunk dependencies chain",
  but with one control task and a borderline separation at chunks of 2, it is evidence, not proof.
  Tagging interactions are small and positive at every R (+0.1 to +0.3), never significant.

## 20. Compute, latency and the failed once seed (REPORT_cost.md, REPORT_pt_checks.md, 2026-12-18)

Reviewer: matched bits is not matched compute or latency; the RoBERTa once seed looked dropped.
bidir/cost.py, untrained weights, RTX 4090, both chunks on one GPU (no network time), median of 50
calls. Relative values are against the once control with the same passes.

- BiLSTM: forward FLOPs are matched by design, within 2%: 4 × 32 is 1.01 and 8 × 16 is 1.02 of
  once. Wall-clock is not: training step 1.34 (L2, R = 4) and 1.49 (R = 8); inference 2.73 vs
  2.08 ms and 5.18 vs 3.63 ms per batch of 32 (L2). The extra time is the per-round message and
  receiver kernels, run in sequence, not arithmetic.
- Transformer (8 layers in every model): the receiver runs once per round, so FLOPs are NOT
  matched: 1.20 of once at R = 4 and 1.54 at R = 8 (L2; 1.20 and 1.53 at L4); training step
  1.31 and 1.71. So the transformer interaction (+2.1 at L2, R = 4) comes with 20% more forward
  FLOPs than its once control. The BiLSTM interaction does not have this confound.
- Pointer chasing (8 layers, n = 16): FLOPs equal (56.0 GFLOPs per batch of 512 for R2_b8,
  R4_b8, R8_b8 and R8_b8_once); training step 1.43 / 1.46 / 1.55 of once (straight-through
  backward through every round); inference 5.21 / 5.32 / 5.73 vs 5.27 ms. full_d3 uses 0.38 of
  the FLOPs.
- Latency across devices: R × B/R needs R synchronisation barriers, once needs 1; with network
  round-trip time t, R = 4 adds about 3t per input. Not measured (single GPU).
- Failed once seed (RoBERTa, blocks of 2, seed 4): no seed was excluded; the reported +3.3
  [+0.4, +6.1] uses all 5. The run did not diverge (15 epochs, dev UAS 82.3, no NaN); its
  crossing error 21.4 equals the no-message model (21.4–21.7 over seeds), so the once model
  converged to ignoring the channel.
- E5 rerun with channel diagnostics (bidir/e5_failed_seed.py, logs/e5.log, logs/e5_seed0.log;
  same training loop, dev diagnostics every 98 steps; results/e5/). The failure reproduces:
  seed 4 test crossing error 20.81 (original 21.4), seed 0 15.75 (original 15.65). It is not a
  quantizer collapse, NaN or dead sender: seed 4's bits stay balanced (mean bit entropy 0.930 at
  the end vs 0.951 for seed 0; no bit constant on 98% of chunks in either), under 1% of pre-sign
  values saturate (0.0066), and the sender gradient is smaller but not vanishing (mean norm
  0.185 vs 0.282 for seed 0; a consequence of low use as much as a cause). The difference is
  use. Giving every dev sentence another sentence's messages costs seed 0 17.2 points of
  crossing accuracy at the end (0.172; already 0.029 by the end of epoch 1) and seed 4 only 1.6
  (0.016; 0.002 at the end of epoch 1). On test, seed 0's crossing error rises from 15.75 to
  31.69 with swapped messages. So seed 4 is a sender-receiver coordination failure in the first
  epoch: informative-looking bits are sent, and the receiver never learns to rely on them. (The
  seed 4 test run with swapped messages was lost: its checkpoint write failed on a full disk.)
- Dropping seed 4 from both arms: +2.2 [+1.2, +3.2] at blocks of 2 and +1.9 [+0.5, +3.3]
  at blocks of 4 (Welch, seed level, from the prediction files).

## 21. E2 more pointer seeds, E6 table loss trained to 100k steps (REPORT_pointer2_n16_k6.md, REPORT_pointer2_n16_k6_long.md, 2026-12-20)

Predictions frozen beforehand in RESPONSE_TO_REVIEW.md. Same task and code as §14–17 (n = 16,
k ≤ 6, curriculum). Logs: logs/e2_seeds.log, logs/e6_tablong.log.

- E2, seeds 2–4 added (5 seeds, 30k steps). Unchanged verdicts: R2_b8 solves k = 2 (100.0) and
  fails k = 3 (22.7 [21.8, 23.5]); R4_b8 solves k = 4 (99.4 [98.6, 99.9]) and fails k = 5 (30.1
  [28.4, 31.6]); one exchange of 64 bits (R8_b8_once) and 256 bits (R8_b32_once) stays at 18.6
  [17.5, 20.1] and 19.2 [18.8, 19.8] at k = 2; full_d3 solves k = 6 (99.1 [98.5, 99.7]).
  Changed: R8_b8 at k = 6 is 86.0 [33.5, 99.5]. Seed 2 added k = 6 at step 7000 and stayed near
  0.31 dev accuracy at k = 6 until 30k; the other 4 seeds reach 98.7–99.5. So "8 rounds learn 6
  hops" holds on 4 of 5 seeds.
- E6, the three once + table-loss configs, seeds 0–1, 100k steps (results/pointer2_n16_k6_long).
  Prediction (k = 4 stays < 30% at every width) REJECTED:

  | bits once | k = 2 | k = 3 | k = 4 | k = 5 | k = 6 | curriculum reached k = 6 at step |
  |---|---|---|---|---|---|---|
  | 64 | 93.2 [90.4, 96.1] | 55.3 [20.6, 90.0] | 44.0 [6.5, 81.6] | 21.1 | 7.0 | never (k ≤ 4, k ≤ 3) |
  | 128 | 99.2 | 98.9 | 95.5 [93.2, 97.8] | 94.5 [91.5, 97.5] | 64.0 [31.7, 96.3] | 92000, 83000 |
  | 256 | 99.6 | 99.3 | 98.2 [97.4, 99.0] | 96.9 [95.0, 98.9] | 64.5 [30.6, 98.4] | 94000, 37000 |

  The k = 6 means average one seed that solved it (96.3, 98.4) with one that had k = 6 in
  training for only 6–8k steps (31.7, 30.6).
- The 30k-step numbers in §17 (k = 3: 42.2, k = 4: 9.1 at 256 bits) were mostly a curriculum
  artifact. Hops enter training only once dev accuracy at the current largest k reaches 0.9; at
  30k steps the taught runs had reached k ≤ 2 or 3, so k ≥ 4 was never trained. Once a hop
  entered training, the taught one-exchange model at 128 or 256 bits learned it within 1k–39k
  steps. This is consistent with sending the whole table, which answers every k.
- What survives: (1) without the table loss, one exchange of 16–256 bits stays at about 19% at
  k = 2 through 30k steps (5 seeds for 64 and 256 bits; dev curve flat, e.g. R8_b32_once seed 2
  between 0.17 and 0.24 from 1k to 30k). Whether it stays flat past 30k is untested, and the
  taught 64-bit runs sat at 0.61–0.66 dev accuracy at k = 2 from 25k to 60k steps before rising, so late
  discovery cannot be ruled out. (2) Rounds learn faster with no extra supervision: R8_b8 (64
  bits in total) added k = 6 by step 6000–8000 on every seed, while the taught runs needed
  37k–94k steps at 2–4× the bits.
- What is withdrawn: "even taught, one exchange stays far behind rounds." Taught at 128 or 256
  bits (2–4× the table), one exchange reaches 95.5–98.2 at k = 4, close to R4_b8's 99.4.

## 22. E7 one exchange without the table loss at 100k steps (REPORT_pointer2_n16_k6_long.md, 2026-12-22)

Prediction frozen beforehand in RESPONSE_TO_REVIEW.md (k = 2 below 30% on every run). CONFIRMED. Same
length and seeds (0-1) as the taught runs of section 21; log logs/e7.log.

| bits once | k = 2, untaught | k = 4, untaught | k = 4, taught (section 21) |
|---|---|---|---|
| 64 | 18.9 [18.7, 19.2] | 19.4 | 44.0 [6.5, 81.6] |
| 128 | 19.3 [18.7, 19.9] | 18.9 | 95.5 [93.2, 97.8] |
| 256 | 19.2 [19.0, 19.4] | 19.7 | 98.2 [97.4, 99.0] |

- The curriculum never got past k = 2 on any of the 6 runs, so k >= 3 was not trained. The claim rests on
  k = 2. Highest k = 2 dev accuracy at any evaluation: 25.0 (R8_b32_once seed 1).
- This closes the open point (1) of section 21 up to 100k steps, with 2 seeds per width. It does not show
  that discovery never happens later.
- The taught-vs-untaught gap is now at equal training length, so it is not a training-time effect.

## 23. E3 one exchange whose receiver re-reads the message (REPORT_reread.md, 2026-12-22)

The published once control reads its 128 bits only after pass 1; the round models read after every pass. Here
the same 128 bits are read again after every pass (EWT, 5 seeds, crossing-arc error; positive = rounds better).

| encoder | L | R | once | once, re-read | rounds | once - rounds | re-read - rounds |
|---|---|---|---|---|---|---|---|
| BiLSTM | 2 | 4 | 15.2 | 15.0 | 13.7 | +1.5 [+1.1, +1.9] | +1.3 [+0.6, +2.0] |
| BiLSTM | 4 | 4 | 17.5 | 17.4 | 16.5 | +1.0 [+0.5, +1.5] | +0.9 [+0.4, +1.4] |
| transformer | 2 | 4 | 18.2 | 15.8 | 16.0 | +2.1 [+1.6, +2.7] | -0.3 [-0.7, +0.2] |
| transformer | 2 | 8 | 18.7 | 15.8 | 15.5 | +3.2 [+2.7, +3.7] | +0.4 [-0.3, +1.0] |
| transformer | 4 | 4 | 20.4 | 19.3 | 18.9 | +1.5 [+1.0, +2.0] | +0.4 [-0.1, +0.8] |
| transformer | 4 | 8 | 20.5 | 19.6 | 18.9 | +1.6 [+1.1, +2.1] | +0.6 [+0.2, +1.1] |

- BiLSTM: the gain survives almost whole. Predicted.
- Transformer: at R = 4 the gain is not separated from receiver re-reading; at L = 2 nothing is left. My prediction
  (about +1.5) was wrong. Only L = 4, R = 8 keeps an interval above 0 (1 of 4 cells, no multiplicity correction).
- WITHDRAWN: "rounds beat one exchange in every encoder". RoBERTa, XLM-R and pointer chasing use the same read-once
  control; their re-read runs are E8-E10 (bidir/reread2.py, launched 2026-12-22).

## 24. E8-E10 the re-read control for RoBERTa, XLM-R, other BiLSTM settings and pointer chasing (REPORT_reread2.md, 2026-12-22)

R = 4, 128 bits, crossing-arc error; gain of 4 x 32 (positive = rounds better), Welch 95% over seeds.

| setting | L | seeds | re-read | rounds | over once | over re-read |
|---|---|---|---|---|---|---|
| RoBERTa, EWT | 2 | 5 | 15.2 | 14.0 | +3.3 [+0.4, +6.1] | +1.2 [-0.1, +2.5] |
| RoBERTa, EWT | 4 | 5 | 14.9 | 14.3 | +2.2 [+0.9, +3.4] | +0.6 [-0.2, +1.4] |
| XLM-R, German | 2 | 3 | 19.3 | 18.4 | +2.2 [+1.0, +3.4] | +0.9 [-0.3, +2.0] |
| XLM-R, German | 4 | 3 | 19.3 | 18.8 | +2.4 [+0.8, +4.0] | +0.6 [-0.2, +1.3] |
| BiLSTM, GUM | 2 | 5 | 15.5 | 14.9 | +1.4 [+0.6, +2.1] | +0.6 [+0.1, +1.1] |
| BiLSTM, German | 2 | 5 | 16.9 | 15.8 | +1.8 [+1.0, +2.6] | +1.1 [+0.5, +1.7] |
| BiLSTM, budget-limited, EWT | 2 | 5 | 17.6 | 14.0 | +4.5 [+3.8, +5.1] | +3.6 [+3.2, +3.9] |
| BiLSTM, budget-limited, EWT | 4 | 5 | 20.4 | 18.5 | +2.1 [+1.4, +2.7] | +1.8 [+1.2, +2.4] |

- All three frozen predictions held. The BiLSTM gain survives in 6 of 6 settings (with section 23). For pretrained
  encoders no interval excludes 0, but all four estimates are positive: inconclusive, not zero.
- No RoBERTa re-read seed ended at the no-message error (range 14.0-16.3 at L = 2).
- Pointer chasing, message re-fed after each of 8 blocks, 30k steps, 2 seeds: k = 2 is 17.9-19.5 at 64, 128 and
  256 bits, and the curriculum never passes k = 2. "One exchange fails at two hops" stands without the table loss.
- FLOPs relative to once (section 23 runs): BiLSTM R4 re-read 1.02, rounds 1.01; transformer L2 R4 1.26 / 1.20, R8 1.67 / 1.54.
- Not rerun with the re-read control: tagging, edge existence, float messages, coreference.

## 25. E11 why one exchange fails: it stalls on the sender's most common value (`bidir/discover*.py`, results/discover_n*, 2026-12-23)

Pointer chasing, one exchange, bits = 2 x table (128 at n = 16), k = 2 test accuracy (%). Prediction = E[max count]/n, exact (paper/make_figures.py,
mode_score); it replaces the simulated values in the log (40.2, 32.43, 19.23, 11.03).

| n | predicted if stalled | seeds, 30k steps | answers that are a most common value |
|---|---|---|---|
| 4 | 53.1 | 100 x 5 (solved) | - |
| 5 | 45.7 | 43.9, 98.8, 44.7, 100.0, 83.0 (2 solved, 1 partial, 2 stalled) | - |
| 6 | 40.1 | 38.6, 39.3, 40.0, 38.8, 40.2 (mean 39.4) | 98.8-100 |
| 7 | 35.8 | 35.1, 35.3, 36.3, 35.4, 36.3 (mean 35.7) | 98.1-99.6 |
| 8 | 32.5 | 31.9, 31.6, 32.4, 32.0, 32.4 (mean 32.1) | 98.4-99.5 |
| 16 | 19.2 | 19.6, 18.5, 19.0, 18.6, 18.2 (mean 18.8) | 91.2-92.2 |

- n = 32 and the 120k-step runs: section 25b. The frozen "at least 90% most common value" fails at n = 32 (81-83%).
- n = 16, 2 seeds each: float 20.3/19.0, deep 19.9/18.1, bc 19.8/17.9, deepbc 19.6/17.3, mq 19.7/18.2: all stall. scaf (rounds faded out, 5 seeds)
  31.0-34.8: leaves the stall, not solved (my prediction of < 30 was false). tabdrop: uninformative (86.0, loss never removed), 1 seed.
- drop256 (table loss off at 14.5k-16.5k steps, 256 bits, 5 seeds): 90.6, 92.8, 90.7, 92.1, 94.0 at 30k. Some seeds dip to 85-88 after removal.
- Asking only about the first m entries (values also < m; so entries and values change together), n = 16, 128 bits: m = 4 100/100; m = 8 33.0, 68.2, 30.9, 31.2, 31.4.
- Growing m from 4 (gate 90%): best at m = 8 89.3, 92.4, 90.3, 89.2, 89.9, but final m 8, 10, 9, 8, 8. Gate 80%: 10, 10. Prediction of reaching 16 false.
- Overlap: one hop per round is Xie et al. (2612.12433), not ours. Mode stall: no earlier report found, search not exhaustive.

### 25b. The last E11 runs: n = 32 and 120k steps (complete 2026-12-23)

- n = 32, 5 seeds, 30k steps: 10.6, 10.3, 9.7, 10.6, 10.5 (mean 10.3) against 11.0 predicted. All stall; 80.7-83.6% of answers are a most common value,
  so the frozen "at least 90%" fails there, as said above. Seed 4 failed once at start (disk full) and was rerun from scratch.
- 120k steps (4x), 2 seeds each: n = 6 38.6, 38.9; n = 16 19.3, 18.5. All stall. The frozen prediction that an n = 6 seed escapes is false.
- Answers that change when only the question changes, all 30k base runs with n >= 6: 2.8-10.9%.

Every run in the long draft's appendix table (written by logs/fill_paper.py):

| model | n | k = 2 accuracy per seed (%) | most common value (%) |
|---|---|---|---|
| base | 4 | 100.0, 100.0, 100.0, 100.0, 100.0 | 67.0-68.5 |
| base | 5 | 43.9, 98.8, 44.7, 100.0, 83.0 | 57.7-100.0 |
| base | 6 | 38.6, 39.3, 40.0, 38.8, 40.2 | 98.8-100.0 |
| base | 7 | 35.1, 35.3, 36.3, 35.4, 36.3 | 98.1-99.6 |
| base | 8 | 31.9, 31.6, 32.4, 32.0, 32.4 | 98.4-99.5 |
| base | 16 | 19.6, 18.5, 19.0, 18.6, 18.2 | 91.2-92.2 |
| base | 32 | 10.6, 10.3, 9.7, 10.6, 10.5 | 80.7-83.6 |
| base, 120k steps | 6 | 38.6, 38.9 | 100.0 |
| base, 120k steps | 16 | 19.3, 18.5 | 94.4-95.7 |
| no rounding | 16 | 20.3, 19.0 | 96.5-97.6 |
| 4 layers first | 16 | 19.9, 18.1 | 90.1-91.4 |
| to all tokens | 16 | 19.8, 17.9 | 91.5-92.8 |
| 4 layers + all tokens | 16 | 19.6, 17.3 | 90.7-91.7 |
| 16 questions | 16 | 19.7, 18.2 | 90.8-91.5 |
| rounds, faded out | 16 | 31.0, 31.9, 34.8, 34.0, 32.7 | 17.9-19.8 |
| taught, then not | 16 | 90.6, 92.8, 90.7, 92.1, 94.0 | 31.9-33.2 |
| m=4 asked | 16 | 100.0, 100.0 | 65.1-66.6 |
| m=8 asked | 16 | 33.0, 68.2, 30.9, 31.2, 31.4 | 35.2-99.7 |

## 26. E12, language version of the stall test: dropped, unresolved (`bidir/lang.py` v9, 2026-12-23)

RoBERTa-base, two 200-token passages, n = 4 facts, 1 seed (900), 15,000 steps. Rule written before: at least 60% crossing accuracy at any check in either arm.
- Two rounds of 64 bits: best check 15.0, last 8.2, final test 5.6 (in-passage questions 100.0). At chance.
- Taught (table loss, 128 bits): best check 38.0, last 35.7; 86.0% of answers are the most common value, 30.3% of the facts right in the message. The teaching loss
  never reached the level at which it is removed.
- Both fail, so the full test was not run. Nine setup versions were tried. The positive controls do not learn, so this says nothing for or against the stall in language.
