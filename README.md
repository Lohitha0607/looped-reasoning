# Looped reasoning: where the hidden step lives

Code for the blog post **"Watching a looped transformer think: where the hidden reasoning step lives"**.

**Question:** when a looped transformer reasons, does each loop do one step? I tested it on a tiny looped model I built from scratch, then on Thinking Machines' [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) through [NDIF](https://ndif.us).

**Findings (short version)**
- **Toy model:** each loop does at most one step; the model uses only as many loops as it needs, and skips loops whenever a shortcut exists (e.g. pointer jumping between facts).
- **Inkling 2 Mini:** the last loop run changes the hidden state the most, and skipping it breaks the model. On two-step puzzles, a linear probe reads the hidden middle step best **at the start name in the question, at layer 12, growing across loop runs (36% → 41% → 46%, control 7–9%, chance 6%)**. Early findings: 590 puzzles, linear probes.

## Try it in your browser
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Lohitha0607/looped-reasoning/blob/main/looped_reasoning.ipynb)

`looped_reasoning.ipynb` trains the toy looped model and probes it after every loop (free on Colab's GPUs, ~10 minutes).

## What's here
| Folder | What |
|---|---|
| `toy/blocks.py` | the transformer block (attention + MLP, RMSNorm, residual), written from scratch |
| `toy/looped.py` | the N-hop puzzle + the looped and normal models (with Inkling-style re-injection and a gate) + curriculum training. `python looped.py looped normal --seed 0 --steps 10000`; add `--loops 2` or `--no-fact-mixing` for the other experiments |
| `toy/probe_steps.py` | linear probes after each loop: when does each hop become readable? |
| `toy/hidden_work.py` | switching loops off + probing the fact positions (pointer jumping) |
| `inkling/sweep.py` | logit lens at all 48 layer visits |
| `inkling/nhop.py` | fictional N-hop puzzles: accuracy + how much the hidden state changes between loop runs |
| `inkling/skip_loops.py` | skipping loop runs (ablation) |
| `inkling/probe_hops.py`, `inkling/probe_positions.py` | probes for the hidden step (last token; 4 positions) |
| `inkling/tuned_collect.py`, `inkling/tuned_train.py` | a tuned lens for Inkling (per-layer translators trained against the model's own final prediction) |
| `inkling/lenses.py` | helper from [ndif-team/looped-lens-challenge](https://github.com/ndif-team/looped-lens-challenge) (MIT) |

## Trained tuned lens
The trained lens (all 48 layer visits) is on Hugging Face: [loh0607/inkling-2-mini-tuned-lens](https://huggingface.co/loh0607/inkling-2-mini-tuned-lens), in this repo's format and in the [tuned-lens](https://github.com/AlignmentResearch/tuned-lens) collection's format.

## Running the Inkling scripts
They need an NDIF API key (`NDIF_API_KEY`, from login.ndif.us) and `nnsight`; the model runs on NDIF, not locally. `sweep.py` and `skip_loops.py` also use the practice questions from the Looped Lens Challenge repo, and `tuned_collect.py` uses TinyStories text. Inkling's weights are not included here: get them from Thinking Machines.

## Thanks
Thinking Machines (Inkling 2 Mini), NDIF and nnsight (model access), Goodfire (early analysis of Inkling).
