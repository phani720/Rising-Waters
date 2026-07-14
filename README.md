# Rising Waters (Flood Prediction)

This project trains a simple ML model to predict flood risk from the provided dataset.

## Contents
- `flood_prediction_.ipynb` – notebook that trains models and saves `rdf.pkl`.
- `data sets/` – dataset files (including `data sets/rainfall in india 1901-2015.xlsx` and `data sets/flood` / `data sets/flood.csv|.tsv|.txt` depending on what exists).
- `rdf.pkl` – serialized trained Random Forest model produced by the notebook.
- `main.js`, `index.html`, `home.html` – front-end assets.

## Train / Rebuild the model
### Option A: Run the notebook
Open `flood_prediction_.ipynb` in Jupyter / VSCode and run all cells.

### Option B: Execute the generated training script
Run:
```bash
python "flood_prediction_.ipynb"
```

> Note: if you want a script runner, use the provided `rewrite_notebook.py` / `inspect_notebook.py` utilities.

## Expected output
After training completes successfully, the notebook writes:
- `rdf.pkl`

## Running (web)
Open `index.html` in a browser.

## Notes
- The training notebook expects a file in `data sets/` named like one of these:
  - `data sets/flood` (CSV-like)
  - `data sets/flood.csv`
  - `data sets/flood.tsv`
  - `data sets/flood.txt`
- The target column is expected to be named `flood`.

## Demo Link
https://drive.google.com/drive/folders/1p8SrEmOsy6wZh5K5GVUdRkzTBQu_8eBw?usp=drive_link
