"""
Change 1: Model tournament
Trains several models on the wine-quality data, logs each one as a named
MLflow run (with a predicted-vs-actual chart), then picks the best by RMSE.
"""
import warnings

import matplotlib
matplotlib.use("Agg")  # save charts to files without opening a window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import ElasticNet, LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature

warnings.filterwarnings("ignore")


def eval_metrics(actual, pred):
    rmse = np.sqrt(mean_squared_error(actual, pred))
    mae = mean_absolute_error(actual, pred)
    r2 = r2_score(actual, pred)
    return rmse, mae, r2


mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("wine-quality-tournament")

csv_url = "https://raw.githubusercontent.com/mlflow/mlflow/master/tests/datasets/winequality-red.csv"
data = pd.read_csv(csv_url, sep=";")

# Same split for every model, so the comparison is fair
train, test = train_test_split(data, random_state=42)
train_x = train.drop(["quality"], axis=1)
test_x = test.drop(["quality"], axis=1)
train_y = train["quality"]
test_y = test["quality"]

candidates = {
    "ElasticNet a=0.2 l1=0.3": ElasticNet(alpha=0.2, l1_ratio=0.3, random_state=42),
    "ElasticNet a=0.5 l1=0.5": ElasticNet(alpha=0.5, l1_ratio=0.5, random_state=42),
    "ElasticNet a=0.8 l1=0.7": ElasticNet(alpha=0.8, l1_ratio=0.7, random_state=42),
    "LinearRegression": LinearRegression(),
    "GradientBoosting n=200": GradientBoostingRegressor(
        n_estimators=200, learning_rate=0.05, random_state=42
    ),
}

for run_name, model in candidates.items():
    with mlflow.start_run(run_name=run_name):
        model.fit(train_x, train_y)
        preds = model.predict(test_x)
        rmse, mae, r2 = eval_metrics(test_y, preds)

        mlflow.log_param("model_type", type(model).__name__)
        mlflow.log_params(model.get_params())
        mlflow.log_metrics({"rmse": rmse, "mae": mae, "r2": r2})

        # Predicted vs actual chart: dots near the dashed line = good predictions
        fig, ax = plt.subplots(figsize=(5, 5))
        ax.scatter(test_y, preds, alpha=0.4)
        ax.plot([3, 8], [3, 8], linestyle="--")
        ax.set_xlabel("Actual quality")
        ax.set_ylabel("Predicted quality")
        ax.set_title(run_name)
        mlflow.log_figure(fig, "pred_vs_actual.png")
        plt.close(fig)

        signature = infer_signature(train_x, model.predict(train_x))
        mlflow.sklearn.log_model(
            model,
            name="model",
            signature=signature,
            skops_trusted_types=["sklearn.tree._tree.Tree"],
        )
        print(f"{run_name:26s} RMSE={rmse:.3f}  MAE={mae:.3f}  R2={r2:.3f}")

best = mlflow.search_runs(order_by=["metrics.rmse ASC"]).iloc[0]
print()
print("Winner:", best["tags.mlflow.runName"])
print("RMSE:  ", round(best["metrics.rmse"], 3))
print("Run ID:", best["run_id"])