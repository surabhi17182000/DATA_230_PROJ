# DATA 230 Final Project: Predicting San Francisco Rents

Surabhi Bengaluru Nagesh, Sudeshna Lakshmi Pallapothu, and Pragya Apurva
San José State University, Fall 2026

## Folders

| Folder | Contents |
|---|---|
| `project/` | Notebooks, Streamlit and Dash apps, trained models, and all data the apps read |

See `project/README_FINAL.md` for the full pipeline and design decisions.

## Run the apps

```bash
cd project
pip install -r requirements_exact.txt   # Python 3.13; exact versions are needed to load the models
python unpack_data.py                    # unpacks the two large CSVs (stored as .csv.gz)
streamlit run streamlit_app.py           # Rent Estimator   -> http://localhost:8501
python dash_app.py                       # Market Explorer  -> http://127.0.0.1:8050
```

## Rerun the notebooks

- `Rent_ML_Models.ipynb` runs as soon as `unpack_data.py` has been run (about 45 minutes). It recreates the
  models and every `ml_*.csv` file.
- `Rent_EDA_Final.ipynb` needs the raw dataset, which is not included because of its size. Download the
  Rent Board Housing Inventory from DataSF
  (https://data.sf.gov/Housing-and-Buildings/Rent-Board-Housing-Inventory/gdc7-dmcn) and save it in
  `project/` as `Rent_Board_Housing_Inventory_20261006.csv`. A newer download may change a few rows.

Both notebooks are saved with their outputs, so all results can be read without running anything.
