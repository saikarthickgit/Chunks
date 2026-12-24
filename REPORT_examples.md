# Examples: crossing arcs fixed by rounds (EWT test, BiLSTM, chunks of 2, 128 bits)

BiLSTM, head selection, chunks of 2 words, 128 bits per chunk, 5 seeds (saved test predictions from bidir/rounds.py). An arc is *fixed by rounds* if 4 x 32 gets it right in >= 4 of 5 seeds and both "4 passes, 128 once" and "1 x 128" get it right in <= 1 of 5, and the same 4 passes with no messages (4 x 0) also get it right in <= 1 of 5, so the arc needs communication and only rounds deliver it. (Without the last condition, some examples were arcs that the no-message model already gets right and that one big early message breaks: a different effect.) The reverse count (once right, rounds wrong) is reported too, so the examples are not cherry-picked without a base rate.

Crossing arcs: 18119. Fixed by rounds (4 x 32 right in >= 4/5 seeds, once, 1 x 128 and no messages (4 x 0) right in <= 1/5): 72 (0.4% of crossing arcs). Reverse (once and 1 x 128 right, 4 x 32 wrong): 25 (0.1%). Separate effect, arcs the no-message model and 4 x 32 get right (>= 4/5) but once gets wrong (<= 1/5): 33.

Mean accuracy on crossing arcs over seeds: 4x32 86.3%, once 84.8%, 1x128 82.5%, 4x0 77.4%, full 87.6%.

## Examples (sentences of 6–16 words; chunk boundaries shown as |)

1. if you | mean fluid | ounces , | 20 , | as opposed | to the | 16 in | america .
   - dependent **,** (word 8), gold head **16** (word 13), 3 chunk(s) apart; 4 x 32 right in 4/5 seeds; once right in 1/5, its most common head **opposed**; 1 x 128 right in 0/5; no messages right in 0/5; full BiLSTM right in 3/5.

2. it is | a cute | little nice | and quiet | library
   - dependent **is** (word 2), gold head **library** (word 9), 4 chunk(s) apart; 4 x 32 right in 5/5 seeds; once right in 1/5, its most common head **nice**; 1 x 128 right in 0/5; no messages right in 1/5; full BiLSTM right in 5/5.

3. did services | i asked | them not | to do | and was | still charged | .
   - dependent **asked** (word 4), gold head **services** (word 2), 1 chunk(s) apart; 4 x 32 right in 5/5 seeds; once right in 0/5, its most common head **did**; 1 x 128 right in 1/5; no messages right in 0/5; full BiLSTM right in 5/5.

4. this is | by far | the best | run dealership | in miami | .
   - dependent **.** (word 11), gold head **dealership** (word 8), 2 chunk(s) apart; 4 x 32 right in 4/5 seeds; once right in 1/5, its most common head **run**; 1 x 128 right in 1/5; no messages right in 0/5; full BiLSTM right in 5/5.

5. it is | a cute | little nice | and quiet | library
   - dependent **it** (word 1), gold head **library** (word 9), 4 chunk(s) apart; 4 x 32 right in 5/5 seeds; once right in 1/5, its most common head **nice**; 1 x 128 right in 0/5; no messages right in 1/5; full BiLSTM right in 5/5.

6. any orders | at or | over $ | 500.00 an | additional 10 | % off | the total | order .
   - dependent **over** (word 5), gold head **at** (word 3), 1 chunk(s) apart; 4 x 32 right in 4/5 seeds; once right in 1/5, its most common head **$**; 1 x 128 right in 1/5; no messages right in 0/5; full BiLSTM right in 1/5.

7. the apartment | only looks | good outsize | , inside | is too | bad .
   - dependent **,** (word 7), gold head **bad** (word 11), 2 chunk(s) apart; 4 x 32 right in 4/5 seeds; once right in 1/5, its most common head **outsize**; 1 x 128 right in 1/5; no messages right in 0/5; full BiLSTM right in 5/5.

8. i faxed | comments to | you on | dash .
   - dependent **dash** (word 7), gold head **faxed** (word 2), 3 chunk(s) apart; 4 x 32 right in 5/5 seeds; once right in 1/5, its most common head **comments**; 1 x 128 right in 1/5; no messages right in 0/5; full BiLSTM right in 5/5.

9. the best | customer service | i 've | come across | for long | time .
   - dependent **.** (word 12), gold head **service** (word 4), 4 chunk(s) apart; 4 x 32 right in 5/5 seeds; once right in 1/5, its most common head **come**; 1 x 128 right in 1/5; no messages right in 0/5; full BiLSTM right in 5/5.

10. i felt | as if | i was | in an | over priced | olive garden | .
   - dependent **if** (word 4), gold head **garden** (word 12), 4 chunk(s) apart; 4 x 32 right in 4/5 seeds; once right in 1/5, its most common head **over**; 1 x 128 right in 0/5; no messages right in 0/5; full BiLSTM right in 3/5.

11. she told | me that | after friday | and saturday | she felt | i was | slowly regressing | .
   - dependent **friday** (word 6), gold head **felt** (word 10), 2 chunk(s) apart; 4 x 32 right in 4/5 seeds; once right in 1/5, its most common head **regressing**; 1 x 128 right in 1/5; no messages right in 0/5; full BiLSTM right in 2/5.

12. come see | how we | continue this | tradition . | "
   - dependent **continue** (word 5), gold head **see** (word 2), 2 chunk(s) apart; 4 x 32 right in 5/5 seeds; once right in 1/5, its most common head **come**; 1 x 128 right in 0/5; no messages right in 1/5; full BiLSTM right in 5/5.

