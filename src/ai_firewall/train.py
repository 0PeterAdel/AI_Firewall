import json
import mlflow
import mlflow.sklearn
import pickle
import pandas as pd
import structlog
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from ai_firewall import config
from ai_firewall.data import load_data, split_data
from ai_firewall.logger import configure_logging

log = structlog.get_logger()

from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer
from ai_firewall.data import feature_table

def to_dicts(texts):
    return feature_table(texts).to_dict(orient="records")

def preprocessing():
    return ColumnTransformer([
        ("structured", make_pipeline(FunctionTransformer(to_dicts, validate=False),
                                     DictVectorizer()), "text"),
        ("words", TfidfVectorizer(max_features=1500, min_df=2), "text"),
    ])

def make_model(classifier):
    return make_pipeline(preprocessing(), classifier)

import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

def scores(y, predicted):
    return {
        "accuracy": float(accuracy_score(y, predicted)),
        "precision": float(precision_score(y, predicted, zero_division=0)),
        "recall": float(recall_score(y, predicted, zero_division=0)),
        "f1": float(f1_score(y, predicted, zero_division=0)),
    }

def rejection(y, probability, threshold):
    y = np.asarray(y)
    probability = np.asarray(probability)
    predicted = (probability >= 0.5).astype(int)
    accepted = np.maximum(probability, 1-probability) >= threshold
    return {
        "rejection_rate": float((~accepted).mean()),
        "coverage": float(accepted.mean()),
        "accepted_f1": float(f1_score(y[accepted], predicted[accepted], zero_division=0)) if accepted.any() else None,
    }

def evaluate(model, df):
    p = model.predict_proba(df[["text"]])[:, 1]
    y = df.label
    predicted = (p >= 0.5).astype(int)
    return scores(y, predicted), confusion_matrix(y, predicted, labels=[0,1]), p


def configurations():
    for c in [1, .1, .01]:
        yield "Logistic Regression", {"C": c}, LogisticRegression(C=c, solver="liblinear", random_state=config.SEED)
    for depth in [3, 6, None]:
        yield "Decision Tree", {"max_depth": depth}, DecisionTreeClassifier(max_depth=depth, random_state=config.SEED)
    for n in [50, 100, 200]:
        yield "Random Forest", {"n_estimators": n, "max_depth": 12}, RandomForestClassifier(n_estimators=n, max_depth=12, random_state=config.SEED, n_jobs=2)

def run_experiments(train, val, only=None):
    results, models = [], {}
    for i, (name, params, classifier) in enumerate(configurations(), 1):
        if only is not None and name != only:
            continue
        model = make_model(classifier)
        model.fit(train[["text"]], train.label)
        metrics, matrix, p = evaluate(model, val)
        train_accuracy = float(model.score(train[["text"]], train.label))
        results.append({"run": i, "model": name, **params, "train_accuracy": train_accuracy, **metrics})
        models[i] = model
        log.info("experiment_finished", run=i, model=name, **metrics)
    return pd.DataFrame(results), models

def ranked(results):
    return results.sort_values(["accuracy", "f1", "run"], ascending=[False, False, True])

def save_results(results, models, external):
    config.REPORTS.mkdir(exist_ok=True)
    results.to_csv(config.REPORTS / "experiments.csv", index=False)
    with (config.REPORTS / "pipelines.pkl").open("wb") as f:
        pickle.dump(models, f)
    best = ranked(results).iloc[0]
    model = models[int(best.run)]
    with (config.REPORTS / "champion.pkl").open("wb") as f:
        pickle.dump({"pipeline": model, "confidence": config.CONFIDENCE}, f)
    metrics, matrix, p = evaluate(model, external)
    report = {"run": int(best.run), "model": str(best.model), "samples": len(external),
              **metrics, "confusion_matrix": matrix.tolist(),
              **rejection(external.label, p, config.CONFIDENCE)}
    (config.REPORTS / "external.json").write_text(json.dumps(report, indent=2))
    print(ranked(results).to_string(index=False))
    print(report)
    return report

def setup():
    mlflow.set_tracking_uri(config.TRACKING_URI)
    mlflow.set_experiment(config.EXPERIMENT)

def log_experiments(results, models):
    setup()
    batch = []
    for row in results.to_dict(orient="records"):
        number = int(row["run"])
        metrics = {k: row[k] for k in ["accuracy", "precision", "recall", "f1", "train_accuracy"]}
        params = {"model": row["model"], "run": number, "confidence": config.CONFIDENCE}
        params.update({k: str(v) for k,v in models[number].steps[-1][1].get_params().items()})
        with mlflow.start_run(run_name=f"{row['model']} {number}") as run:
            mlflow.log_params(params)
            mlflow.log_metrics(metrics)
            info = mlflow.sklearn.log_model(models[number], name="model",
                serialization_format="cloudpickle", pip_requirements=["scikit-learn", "pandas", "cloudpickle"])
            batch.append({"run": number, "run_id": run.info.run_id, "uri": info.model_uri, **metrics})
    pd.DataFrame(batch).to_csv(config.REPORTS / "mlflow_runs.csv", index=False)
    print("Logged runs:", len(batch))
    return pd.DataFrame(batch)


def main():
    configure_logging()
    main_data, external = load_data()
    train, val = split_data(main_data)
    results, models = run_experiments(train, val)
    save_results(results, models, external)
    log_experiments(results, models)

if __name__ == "__main__":
    main()
