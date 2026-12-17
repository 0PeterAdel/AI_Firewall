import json
import shutil
import tempfile
import mlflow
from ai_firewall import config
from ai_firewall.train import setup

def main():
    setup()
    uri = f"models:/{config.MODEL_NAME}@{config.ALIAS}"
    config.MODEL.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as temp:
        path = mlflow.artifacts.download_artifacts(artifact_uri=uri, dst_path=temp)
        shutil.copytree(path, config.MODEL, dirs_exist_ok=True)
    (config.MODEL / "policy.json").write_text(json.dumps({"confidence": config.CONFIDENCE}))
    print("Exported:", config.MODEL)

if __name__ == "__main__":
    main()
