# Titanic Survival Prediction — Logistic Regression

A Flask application that predicts a Titanic passenger's survival class using a trained logistic regression classifier.

## Project overview
- **Task:** Binary classification — `Survived` or `Did Not Survive`
- **Algorithm:** Logistic Regression (`max_iter=1000`)
- **Stack:** Python, pandas, scikit-learn, joblib, Flask
- **Saved pipeline:** `model/titanic_survival_model.pkl`

## Input data
The web form accepts `Pclass`, `Sex`, `Age`, `Fare` and `Embarked`.

## Methodology
In `model/model_development.py`, missing `Age` is filled with its median and missing `Embarked` with its mode. The script then performs an 80/20 split (`random_state=42`). A `ColumnTransformer` scales numeric age/fare and one-hot encodes passenger class, sex and embarkation port. Logistic regression is trained and evaluated using accuracy and a classification report. The fitted preprocessing-and-model pipeline is saved using joblib.

The repository does not include a verified published evaluation score, so no accuracy percentage is claimed here.

## Run locally

```bash
git clone https://github.com/Dayomikun1/Titanic_Project.git
cd Titanic_Project
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

Visit `http://127.0.0.1:5000/` and submit passenger information. To retrain, run `python model_development.py` inside `model/`.

## Repository structure
- `app.py` — Flask inference endpoint
- `templates/index.html` — web form
- `model/model_development.py` — training script
- `model/train.csv`, `model/test.csv` — dataset files
- `model/titanic_survival_model.pkl` — saved pipeline

## Deployment and limitations
The repository's deployment note contains an incorrectly formatted URL starting with `hhttps://`; the live URL needs verification. This is an educational classifier, not a deterministic reconstruction of historical outcomes. `app.py` currently enables Flask debug mode; disable debug for production deployments.
