# Pre-registration: part-of-speech tagging as the non-chained control

Written 2026-11-24, before any tagging run exists (code: bidir/tagging.py).

## Question
Coreference (FINDINGS §6) showed no round effect, but it also had almost no cross-chunk gap for
messages to close (messages did not help even once). So it cannot separate "the task has no chained
dependency" from "there is nothing to recover". Tagging is chosen to have a real cross-chunk gap
(a word's tag depends on its neighbours, which at chunks of 2 are mostly in other chunks) while
each label needs, to a first approximation, one hop of outside information (a neighbour's identity),
not a chain.

## Setup
UPOS tagging from words only (the gold UPOS input the parser uses is removed), UD English EWT,
same BiLSTM, same chunking, same channel and same training loop as REPORT_rounds.md. Blocks of 2 and 4 words.
Configs: full, 1 × 0, 1 × 128, and for R in {2, 4, 8}: R × 128/R, R passes with 128 bits once,
R × 0. Seeds 0–4. Metric: token error % on test.

## Predictions (written before running)
1. A gap exists: error(1 × 0) − error(full) > 0 at both block sizes, and messages close part of
   it: error(1 × 0) − error(1 × 128) > 0 with a seed-level 95% CI above 0.
2. Rounds add nothing beyond one exchange: interaction at R = 4,
   error(R once) − error(R × 128/R), has a seed-level 95% CI that includes 0, at both block sizes.
3. Relative to the gap, the interaction is smaller than for parsing: interaction / chunking cost at
   R = 4 is less than half of the same ratio for head selection (all arcs, same seeds, same block
   size, from results/rounds).

If prediction 2 fails (a clear positive interaction on tagging), the claim "rounds help only when
labels need chained cross-chunk information" is rejected in that form and reported as such.
