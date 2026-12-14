import pandas as pd
import mlflow
import mlflow.sklearn

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

import numpy as np
import yaml
import logging
import os
import pickle
import json

from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

root = Path(__file__).resolve().parent.parent.parent


def load_config():
    with open(root / "configs/config.yaml") as f:
        return yaml.safe_load(f)


def train(config: dict):
    """Entraînement d'un modèle de recommandation basique."""
    df = pd.read_csv(config["data"]["processed_path"])

    seed = config.get("model", {}).get(
        "seed", config.get("data", {}).get("random_seed", 42)
    )

    train_df, test_df = train_test_split(
        df, test_size=config["data"]["test_size"], random_state=seed
    )

    train_matrix = train_df.pivot_table(
        index="user_id", columns="movie_id", values="rating_normalized", fill_value=0
    )

    movie_means = train_df.groupby("movie_id")["rating_normalized"].mean()

    test_df["predicted"] = test_df["movie_id"].map(movie_means).fillna(0.5)

    rmse = np.sqrt(
        mean_squared_error(test_df["rating_normalized"], test_df["predicted"])
    )

    logger.info(f"RMSE : {rmse:.4f}")

    os.makedirs("models", exist_ok=True)

    with open(root / "models/recommender.pkl", "wb") as f:
        pickle.dump(movie_means, f)

    metrics = {"rmse": float(rmse)}

    with open(root / "models/metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    return rmse, movie_means


if __name__ == "__main__":

    mlflow.set_experiment("recommender-baseline")

    with mlflow.start_run(run_name="baseline-mean"):
        config = load_config()

    if "model" in config:
        mlflow.log_params(config["model"])

    rmse, model = train(config)

    mlflow.log_metric("rmse", rmse)

    logger.info("Run MLflow enregistré!")