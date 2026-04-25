# Dataset

The training script (`train_model.py`) auto-detects what's inside this folder:

1. **Kaggle "Fake and Real News" dataset** — drop in:
   - `Fake.csv`
   - `True.csv`
   (each must have a `text` column)

2. **Custom CSV** — drop in `news.csv` with columns:
   - `text`  — the news content
   - `label` — `FAKE` or `REAL` (or `1` / `0`)

3. **Nothing here?** — `train_model.py` will automatically fall back to a
   built-in seed dataset (50 hand-crafted examples) so the project always
   runs out of the box for demos.
