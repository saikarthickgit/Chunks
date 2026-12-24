# What counts toward the 128-bit budget

Applies to the rounds study (`bidir/rounds.py`, `bidir/pretrained.py`, `bidir/channel.py`).
Enforced by two tests in `tests/test_channel.py`: `test_bit_budget_is_128_sign_bits_per_chunk`
(all values at the quantizers are ±1 and their dimensions sum to 128) and
`test_pretrained_only_the_quantized_messages_cross` (with messages frozen, a chunk's states do not
change when other chunks change). The BiLSTM and from-scratch transformer have matching isolation
tests.

## The channel

- **Unit:** one sign bit. A linear map of the chunk summary gives d numbers z; the message is
  sign(z), with z ≥ 0 → +1. Deterministic, no channel noise.
- **Gradients:** straight-through. Forward uses sign(z); backward uses the gradient of tanh(z).
- **Chunk summary:** the BiLSTM's final forward and backward states, or the mean of word states
  (transformer; first subword per word for RoBERTa).
- **Direction:** both. Every non-empty chunk broadcasts one message per round; all chunks send
  simultaneously, to all other chunks, the same message. There is no routing.
- **Budget:** 128 bits sent per chunk per sentence over all rounds. R × 128/R sends 128/R bits
  after each of R passes (or 8/R, 12/R layers). The once control sends all 128 after the first
  pass; the depth control sends none.
- **Later messages depend on earlier ones:** a chunk's message in round k is computed from states
  that have already absorbed rounds 1…k−1. This is the only difference between R × 128/R and once.
- **Receiver:** each word attends over the other chunks' messages. This is local computation and
  costs no bits.

A broadcast is counted once per sender. A chunk receives 128 × (C − 1) bits, and a sentence with C
chunks sends 128 × C. Mean over test sentences:

| blocks of | EWT chunks | EWT bits per sentence | EWT bits per word | GSD chunks | GSD bits per sentence | GSD bits per word |
|---|---|---|---|---|---|---|
| 2 | 6.7 | 860 | 66.4 | 8.8 | 1121 | 65.8 |
| 4 | 3.6 | 462 | 35.7 | 4.6 | 592 | 34.7 |
| 8 | 2.1 | 265 | 20.4 | 2.5 | 326 | 19.1 |
| 16 | 1.3 | 172 | 13.3 | 1.5 | 197 | 11.5 |

## What is not counted

A reviewer should see these stated, because each one is information outside the 128 bits.

1. **The decoder is central and unlimited.** The biaffine scorer (and the edge and coreference
   heads) compares final word states from different chunks with no bit limit. The budget limits how
   much each state knows about other chunks, not the decoder. So this is not a distributed parsing
   protocol, and the 0-bit model can still attach arcs across chunks. Only pointer chasing is
   strictly limited, because its answer is read at one token.
2. **Training is unlimited.** Gradients flow across chunks through the messages, and weights are
   shared by all chunks. The budget holds at inference only.
3. **The chunk grid is shared knowledge.** A word knows its chunk index (an embedding given to the
   decoder), and the receiver knows each sender's relative offset (clamped to ±16). Neither is
   transmitted, since both follow from the fixed grid.
4. **The number of non-empty chunks is known to receivers.** Attention runs over existing chunks,
   so a message model can learn the sentence length in chunks: at most log2(C) bits, not charged.
   All message arms share this; the 0-bit model has no read, so it does not get it.
5. **Shared special token.** Every RoBERTa word attends to `<s>`, which attends only to itself, so
   it is constant and carries nothing. `</s>` attends to itself and nobody attends to it.
6. **Capacity, not entropy.** 128 is an upper bound on what is sent. The entropy of the messages
   was not measured.

No routing decisions, token indices, requests or timing carry information in this study. The
adaptive-request experiment in section 3 of `FINDINGS.md` is separate: 48 bits per request, plus the
choice of which words ask.

## Leaks found and fixed in the pretrained model

Both were found by tests, and both affected RoBERTa only.

- Words could attend to `</s>`, whose position depends on sentence length. Fixed before any full
  run.
- Position ids counted subwords from the start of the sentence, so a chunk could learn how many
  subwords came before it. This one was present in the first 164 pretrained runs. Position ids now
  use the word grid plus the offset inside the chunk. The old runs stay in `results/rounds/` and
  `REPORT_pt_checks.md` section 2 measures the effect.

## Baselines

- **Mean channel** (CommNet's channel): the same sign bits and rounds; every word receives the mean
  of the other chunks' messages.
- **Bottleneck tokens** (after Nagrani et al. 2021): 4 float tokens per chunk, averaged across
  chunks after each of 12 layers. That is 4 × 768 × 32 = 98,304 bits per exchange and 1,179,648 per
  chunk per sentence, so it is not budget-limited. It shows what a standard iterative fusion method
  reaches without a limit. Measured, it does not show that: it stays near the no-communication
  model at blocks of 2, and some seeds gain nothing at blocks of 4 (REPORT_pt_checks.md). Tokens do
  carry information across chunks (checked by changing the other chunks), so this is not a plumbing
  bug; averaging over many chunks or training may be to blame, and neither was tested. It is an
  untuned adaptation, not evidence that a competitive iterative method loses to 128 bits.
