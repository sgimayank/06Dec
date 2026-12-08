# Code sources

Canonical runnable script:

```text
code/reverse_engineer_ensemble.py
```

Run from the repository root or any working directory:

```bash
python 08_Dec_Continue/experiments_completed/EXP-008_textview_majority_ensemble/code/reverse_engineer_ensemble.py
```

Required local inputs, produced by EXP-002/EXP-003:

```text
exp2_meld/results/amb20/full/probs.npz
exp2_meld/results/amb20/full/utterances_best.csv
exp2_meld/results/digemo50/full/probs.npz
exp3_views/runs/cpu/test_probs.npz
```

The script writes all outputs into:

```text
08_Dec_Continue/experiments_completed/EXP-008_textview_majority_ensemble/results/
```

No model training is performed and no combiner is fitted.
