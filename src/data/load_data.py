import pandas as pd
import yaml
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

root = Path(__file__).resolve().parent.parent.parent


def load_config(config_path: str = root / "configs/config.yaml") -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)


def load_ratings(config: dict) -> pd.DataFrame:
    logger.info("Chargement des donnees...")

    df = pd.read_csv(
        root / "data/raw/ml-1m/ratings.dat",
        sep="::",
        names=["user_id", "movie_id", "rating", "timestamp"],
        engine="python",
    )

    logger.info(f"Dataset charge: {len(df)} ratings")
    logger.info(f"Users: {df['user_id'].unique()}")
    logger.info(f"Films: {df['movie_id'].unique()}")

    return df


def preprocess(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Preprocessing de base."""
    df = df.drop_duplicates(subset=["user_id", "movie_id"])

    df["rating_normalized"] = df["rating"] / 5.0

    output_path = config["data"]["processed_path"]
    df.to_csv(output_path, index=False)
    logger.info(f"Données sauvegardées : {output_path}")

    return df


# Exécution
if __name__ == "__main__":
    config = load_config()
    df = load_ratings(config)
    df = preprocess(df, config)
