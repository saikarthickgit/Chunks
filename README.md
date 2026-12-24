# What chunked encoders learn to send

Code, saved results and paper drafts for *Enough Bits, Wrong Message: What Chunked Encoders
Learn to Send in One Exchange*.

An input is split into chunks that are encoded separately, so anything that crosses a split must
travel through a message with a fixed number of bits. We compare sending those bits all at once
with spreading them over several rounds.

- Drafts: [short](paper/latex_short/main.pdf), [long](paper/latex/main.pdf)
- All results in one place: [FINDINGS.md](FINDINGS.md)

## Main results

**One exchange stalls.** The task is two-party pointer chasing with two hops. One exchange has enough
bits for the sender's whole table (twice its size), but from table size 6 up, models trained on the
task alone mostly answer with the most common value in the table. The expected score of that answer
depends only on the table size:

| Table size | Predicted if stalled (%) | Accuracy, mean of 5 seeds (%) |
|---|---|---|
| 6 | 40.1 | 39.4 |
| 7 | 35.8 | 35.7 |
| 8 | 32.5 | 32.1 |
| 16 | 19.2 | 18.8 |
| 32 | 11.0 | 10.3 |

- Size 4 is always solved. Size 5 is mixed: 43.9, 98.8, 44.7, 100.0 and 83.0.
- Four times the training does not help: 38.6 and 38.9 at size 6, 19.3 and 18.5 at size 16.
- Models first taught to send the table (256 bits) keep 90.6-94.0% after the teaching loss is removed.

**Dependency parsing.** With 128 bits per chunk, a BiLSTM using four rounds makes 0.6-1.3 points fewer
errors on arcs that cross chunks than one that sends the bits once and re-reads them. For a
transformer, RoBERTa and XLM-R, most of the apparent gain disappears once the receiver re-reads.

**Limits.** The stall is shown on one synthetic task. A version with real text was dropped because even
its positive controls did not learn it (FINDINGS.md, section 26).

## Setup

Python 3.11 with PyTorch 2.6 and CUDA, plus `numpy`, `scipy`, `matplotlib`, `conllu`, `transformers`, `triton` and `pytest`.
Run everything from the repository root.

The parsing experiments need Universal Dependencies files in `data/`, named like
`en_ewt-ud-train.conllu` (train, dev and test): English EWT, and English GUM and German GSD r2.14 from
`https://raw.githubusercontent.com/UniversalDependencies/UD_{English-GUM,German-GSD}/r2.14/`.
Pointer chasing generates its own data.

```bash
python paper/make_figures.py    # paper figures, from results/
python logs/check_paper.py      # recompute the stall numbers and look them up in both drafts
python -m pytest tests          # some tests need a GPU, one needs data/

python -m bidir.discover one base 0 30000             # one stall run, table size 16
P2_N=6 python -m bidir.discover one base 0 30000      # the same, table size 6
```

A run whose result file already exists in `results/` is skipped; move that file away to rerun it.

## Layout

| Path | Contents |
|---|---|
| `bidir/pointer2.py` | pointer chasing: task, rounds and one-exchange models |
| `bidir/discover.py`, `discover2.py`, `discover3.py` | the stall experiments |
| `bidir/rounds.py`, `channel.py`, `pretrained.py` | parsing with BiLSTM, transformer, RoBERTa and XLM-R |
| `bidir/reread.py`, `reread2.py` | control whose receiver re-reads one message after every pass |
| `bidir/p0.py`, `law.py`, `tagging.py`, `cost.py`, `analysis.py` | bit-limited decoder, budget sweep, tagging control, compute cost, probes |
| `bidir/lang.py` | the dropped real-text version of the stall test |
| other `bidir/*.py`, `run_all.sh` | earlier experiments, described in their docstrings and `REPORT*.md` |
| `results/` | one JSON file per run |
| `REPORT*.md` | tables per experiment |
| `paper/` | LaTeX sources, figures and the figure script |
| `logs/` | launch scripts, draft templates and paper checks |

To change a draft, edit `logs/short_template.tex` or `logs/long_template.tex`, not `main.tex`, then:

```bash
python logs/fill_paper.py logs/short_template.tex paper/latex_short/main.tex
python logs/fill_paper.py logs/long_template.tex paper/latex/main.tex
```

## Not included

Datasets, model checkpoints, per-sentence predictions (`.npz`, about 180 MB) and raw logs. Reports that
read predictions or checkpoints need those runs repeated first. Some files mention `RELATED_WORK.md`
and `RESPONSE_TO_REVIEW.md`: these are working notes that are not published here.
