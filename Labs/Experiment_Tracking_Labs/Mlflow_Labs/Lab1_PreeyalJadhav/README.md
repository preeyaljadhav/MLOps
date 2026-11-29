# MLflow Lab 1: Experiment Tracking (Preeyal Jadhav)

This is my version of the professor's MLflow Lab 1 (`Labs/Experiment_Tracking_Labs/Mlflow_Labs/Lab1`).
The original `Lab1` folder is left untouched. All my work is in this folder.

**Tested on:** macOS (Apple Silicon), Python 3.14.2, MLflow 3.18.0. Exact versions are pinned in `requirements.txt`.

---

## What the original lab covers

1. **Tracking runs:** each training attempt records its settings (parameters), scores (metrics) and the trained model.
2. **Manual logging vs autologging:** `linear_regression.py` logs everything by hand; `starter.ipynb` shows `mlflow.autolog()` doing it in one line.
3. **The MLflow dashboard:** comparing runs side by side and viewing registered models.
4. **Loading a saved model** and predicting without retraining.
5. **Serving a model** as a local web service and getting predictions over HTTP (`serving.ipynb`).

---

## My change: Model tournament (`model_tournament.py`)

The original lab trains one model per run and compares runs by eye in the dashboard.
My script trains **5 models on the same data split** in one go, then **picks the winner automatically**.

What's new compared to the original lab:

- **A new model type:** `GradientBoostingRegressor`, which is not used anywhere in the original lab. It competes against three ElasticNet settings and a plain LinearRegression.
- **Automatic winner selection:** the script uses `mlflow.search_runs(order_by=["metrics.rmse ASC"])` to find the best run in code.
- **A chart saved with every run:** `mlflow.log_figure` stores a predicted-vs-actual plot as an artifact of each run.
- **Readable run names and a dedicated experiment** (`wine-quality-tournament`).
- **A fair comparison:** every model uses the same `random_state=42` train/test split.

### Results (red wine quality, 3–9 scale)

| Model | RMSE ↓ | MAE ↓ | R2 ↑ |
|---|---|---|---|
| ElasticNet a=0.2 l1=0.3 | 0.695 | 0.556 | 0.218 |
| ElasticNet a=0.5 l1=0.5 | 0.744 | 0.604 | 0.106 |
| ElasticNet a=0.8 l1=0.7 | 0.785 | 0.645 | 0.003 |
| LinearRegression | 0.623 | 0.500 | 0.372 |
| **GradientBoosting n=200** | **0.592** | **0.469** | **0.434** |

**Takeaways:**

- **Gradient Boosting wins on every metric.** It explains about 43% of the variation in wine quality, roughly double the best ElasticNet. It can learn non-linear patterns; the other models can only fit straight lines.
- **Plain LinearRegression beats all three ElasticNets.** ElasticNet's regularization held the model back too much on this dataset. With alpha=0.8 it predicts almost the same score for every wine (R2 ≈ 0).
- **Even the winner struggles at the extremes.** It over-predicts the worst wines and under-predicts the best ones, because most wines in the dataset are rated 5 or 6, so there are few examples of very bad or very good wines.

![Tournament output](images/08_tournament_terminal.png)
![Tournament runs](images/09_tournament_runs.png)
![Tournament metrics](images/10_tournament_compare_metrics.png)
![Chart stored as a run artifact](images/11_tournament_artifact_in_mlflow.png)

| Gradient Boosting (winner) | ElasticNet a=0.8 (worst) |
|---|---|
| ![GB](images/12_pred_vs_actual_gradientboosting.png) | ![EN](images/13_pred_vs_actual_elasticnet.png) |

Dots close to the dashed line are good predictions. Gradient Boosting follows the line; the weak ElasticNet predicts a flat band around 5.5–5.8 for every wine.

---

## Updates so the lab runs on Python 3.14 / MLflow 3.18

The original lab was written for an older MLflow. I made these fixes in my copy:

- **Safer model format:** MLflow 3.x saves scikit-learn models with `skops`, which rejects tree-based models unless their internal type is explicitly trusted. I added `skops_trusted_types=["sklearn.tree._tree.Tree"]` when logging the Random Forest and Gradient Boosting models.
- **Deprecated argument:** replaced `log_model(model, "model")` with `log_model(model, name="model")`.
- **Wrong model name:** `serving.ipynb` registered a LinearRegression model as `"RandomForest"`. I renamed it to `DiabetesLinearRegression`.
- **Hard-coded paths:** replaced paths like `mlruns/0/<professor's run id>/artifacts/model` with `runs:/<run_id>/model`, which works on any machine.
- **Typo:** `linear_regression.py` printed `l2_ratio` instead of `l1_ratio`.
- **Safer serving:** served the model on `127.0.0.1` (this laptop only) instead of `0.0.0.0` (anyone on the network).
- **Pinned versions** in `requirements.txt`.

---

## How to run

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Original lab script (try different alpha / l1_ratio values)
python linear_regression.py 0.2 0.3

# My change
python model_tournament.py

# Dashboard: open http://127.0.0.1:5001
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001
```

Serving a model (use a Run ID printed by a script or shown in the dashboard):

```bash
export MLFLOW_TRACKING_URI=sqlite:///mlflow.db
mlflow models serve -m "runs:/<RUN_ID>/model" -h 127.0.0.1 -p 5001 --env-manager local
```

**Notebooks:** select the `.venv` kernel. Skip the `!mlflow ui` and `!mlflow models serve` cells, because they never finish and freeze the notebook. Run those commands in a terminal instead.

MLflow's local records (`mlflow.db`, `mlruns/`) are not committed. Running the scripts recreates them.

---

## Screenshots from the original lab

![Runs table](images/01_runs_table.png)
![Comparing runs](images/02_compare_chart.png)
![Compare metrics](images/03_compare_metrics.png)
![Model registry](images/04_model_registry.png)
![Logging a model with the skops fix](images/05_starter_log_model.png)
![Loading a model by Run ID](images/06_starter_load_model.png)
![Serving predictions with 200 OK](images/07_serving_predictions.png)