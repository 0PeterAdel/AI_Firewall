import mlflow
import pandas as pd
from ai_firewall import config
from ai_firewall.train import setup

def main():
    setup()
    runs = pd.read_csv(config.REPORTS / "mlflow_runs.csv")
    best = runs.sort_values(["accuracy", "f1", "run"], ascending=[False, False, True]).iloc[0]
    version = mlflow.register_model(best.uri, config.MODEL_NAME)
    client = mlflow.MlflowClient()
    client.set_registered_model_alias(config.MODEL_NAME, config.ALIAS, version.version)
    uri = f"models:/{config.MODEL_NAME}@{config.ALIAS}"
    print("Champion:", uri, "version", version.version)
    mlflow.sklearn.load_model(uri)

if __name__ == "__main__":
    main()
