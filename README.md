# Statistical Machine Translation Pipeline

A complete statistical machine translation system trained on the **Europarl parallel corpus** (Swedish ↔ English). Implements the classical SMT pipeline from scratch in pure Python.

## Pipeline

```
Parallel Corpus
    ↓
IBM Model 1  →  EM word alignment (translation probabilities)
    ↓
IBM Model 2  →  Positional alignment model
    ↓
Phrase Table →  Extract phrase pairs from Viterbi alignments
    ↓
Beam Search  →  Decode with n-gram LM + distortion + word penalty
    ↓
BLEU Score   →  Evaluate translation quality
```

## Results (Swedish → English, Europarl test set)

| Model | LM | Beam Size | BLEU |
|---|---|---|---|
| IBM Model 1 | Trigram | 1 | 0.458 |
| IBM Model 1 | Trigram | 10 | **0.479** |
| IBM Model 2 | Trigram | 10 | 0.479 |

## Tech Stack

- Python 3.10+ (standard library only — no ML frameworks)
- `tqdm` (progress bars)
- `typing_extensions`

## Project Structure

```
smt/
└── pipeline.py       IBM Models, LanguageModel, BeamSearchDecoder, BLEU
notebooks/
└── demo.ipynb        Step-by-step walkthrough on the Europarl corpus
```

## Data

Download [Europarl v7](http://www.statmt.org/europarl/) and place these files in `dat410_europarl/`:

```
europarl-v7.sv-en.lc.sv
europarl-v7.sv-en.lc.en
europarl-v7.de-en.lc.de
europarl-v7.de-en.lc.en
europarl-v7.fr-en.lc.fr
europarl-v7.fr-en.lc.en
```

## Setup

```bash
pip install tqdm typing_extensions jupyter
```

## Run

```bash
jupyter notebook notebooks/demo.ipynb
```

Or import directly:

```python
from smt.pipeline import IBMModel1, IBMModel2, BeamSearchDecoder, Utilities

pairs = Utilities.read_parallel_translation("sv.txt", "en.txt")
ibm1 = IBMModel1(num_iterations=50).train(pairs)
```

## Key Concepts

| Concept | Implementation |
|---|---|
| EM word alignment | E-step: fractional counts; M-step: normalize → `IBMModel1` |
| Positional alignment | Joint probability over source position → `IBMModel2` |
| Beam search | Maintain top-k hypotheses; prune by `beam_width` log-prob threshold |
| Distortion model | Penalize reordering by `log(distortion_factor) × |jump|` |
| n-gram LM | Laplace-smoothed n-gram with `<START>` / `<END>` padding |
| BLEU | Modified precision with brevity penalty → `compute_bleu_score` |
