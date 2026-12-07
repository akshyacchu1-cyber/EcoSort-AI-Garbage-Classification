# EcoSort AI – Improved Project

## Added improvements
- Single-image waste material classification with model confidence.
- Low-confidence / non-waste rejection.
- Biodegradability and recyclability guidance (rule-based, not independent AI outputs).
- Dashboard with prediction totals and category chart.
- SQLite history, per-record delete, and downloadable PDF reports.
- Upload validation, 8 MB file limit, port 5001.

## Model and dataset notice
The pretrained model is downloaded from the upstream GitHub repository by `python download_assets.py`; it is not bundled in this ZIP. The training dataset is not included. The source model predicts material classes; biodegradability and recyclability are mapped using rules, not separately trained outputs. Do not claim 90/95% accuracy without evaluation on a held-out test set.

## Windows setup (Python 3.11 recommended)
```powershell
py -3.11 -m venv venv
.\venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python download_assets.py
python app.py
```
Open http://127.0.0.1:5001

## Source
See `.git-source.txt`. This is a Flask adaptation of the referenced GitHub project.
