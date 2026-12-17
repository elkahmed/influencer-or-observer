# Influencer or Observer

Tweet classification for the Kaggle competition *Influencer or Observer:
Predicting Social Roles* (2026). Deep learning course project, SPEIT, spring 2026.

Team North-A: Ahmed El Khouly, Yanis Rabia.

## Problem

Each sample is one tweet with its full user object (bio and account metadata).
The task is to predict whether the author is an influencer or an observer, tweet
by tweet. The metric is accuracy.

| | Train | Test |
|---|---|---|
| Users | 38,560 | 25,890 |
| Tweets | 154,914 | 103,380 |

## Method

- **Multimodal model.** The tweet text and the user bio are encoded together
  (`[TWEET] ... [BIO] ...`) by a transformer. About 45 metadata features (activity
  ratios, listed counts, profile customization, posting hour, quoted-user stats...)
  go through an MLP and are fused with the text representation before the
  classification head.
- **Two text backbones**, fine-tuned with LoRA (r = 16 on q/k/v), adversarial weight
  perturbation (AWP) and label smoothing: `almanach/camembert-base` and
  `cardiffnlp/twitter-xlm-roberta-base`.
- **LightGBM** on the metadata features only.
- **Stacking.** A cross-validated logistic regression combines the out-of-fold
  probabilities of the three models.
- **Validation.** All tweets of an account share the same label, so the 5 folds are
  grouped by account to avoid leakage. Decision thresholds are tuned on
  out-of-fold predictions.

Also tested and not kept: mDeBERTa, CamemBERTv2, CamemBERTa-v2, CamemBERT-large,
XLM-R-large.

## Results

Out-of-fold accuracy (5-fold, grouped by account):

| Model | OOF accuracy |
|---|---|
| LightGBM (metadata only) | 0.8398 |
| XLM-R-Twitter + LoRA | 0.8475 |
| CamemBERT-base + LoRA | 0.8488 |
| CamemBERT + LightGBM (stack) | 0.8509 |
| CamemBERT + XLM-R (stack) | 0.8513 |
| All three (stack) | 0.8517 |

The final submission (stack of the three models) scored **0.855** on the Kaggle
leaderboard. Our first submission scored 0.838.

## Run

`influencer_or_observer.ipynb` runs the whole pipeline: parsing, feature
engineering, training of both transformers, LightGBM, stacking and export of
`submission_v12_stack.csv`.

1. Python 3.10+ and a CUDA GPU with 24 to 32 GB of memory. The first cell installs
   the dependencies (`transformers`, `peft`, `scikit-learn`, `lightgbm`, `pandas`...).
2. Download the competition data from Kaggle and place `train.jsonl` and
   `kaggle_test.jsonl` in `data/raw/Kaggle2025/`, or set your Kaggle API token in
   the download cell. The data is not included in this repository.
3. Run all cells in order. About 2 h 45 on a single RTX 5090.
