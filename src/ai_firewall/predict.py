import json
import os
import pandas as pd
import mlflow.sklearn
import structlog
from ai_firewall import config
from ai_firewall.schemas import Prompt, Prediction

log = structlog.get_logger()

def load_model():
    if os.environ.get('FIREWALL_MODEL_SOURCE') == 'registry':
        from ai_firewall.train import setup
        setup()
        uri = f'models:/{config.MODEL_NAME}@{config.ALIAS}'
        return mlflow.sklearn.load_model(uri), config.CONFIDENCE
    if not (config.MODEL / "MLmodel").exists():
        raise FileNotFoundError("Run uv run export first.")
    model = mlflow.sklearn.load_model(str(config.MODEL))
    threshold = json.loads((config.MODEL / "policy.json").read_text())["confidence"]
    return model, threshold

def predict(model, threshold, text):
    text = Prompt(text=text).text
    p = float(model.predict_proba(pd.DataFrame({"text": [text]}))[0, 1])
    label = int(p >= .5)
    confidence = max(p, 1-p)
    decision = "reject" if confidence < threshold else ("block" if label else "allow")
    log.info("prediction_made", label=label, decision=decision)
    return Prediction(label=label, injection_probability=p, confidence=confidence, decision=decision)

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("text", nargs="?", default="Explain the water cycle.")
    args = parser.parse_args()
    print(predict(*load_model(), args.text).model_dump())

if __name__ == "__main__":
    main()
