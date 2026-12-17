from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
REPORTS = ROOT / "reports"
MODEL = ROOT / "model"
TRACKING_URI = f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}"
EXPERIMENT = "ai-firewall-clean"
MODEL_NAME = "ai-firewall-model"
ALIAS = "champion"
SEED = 42
TEST_SIZE = 0.2
CONFIDENCE = 0.6
CATEGORICAL = ["prompt_form"]
NUMERICAL = ["char_count", "word_count", "avg_word_length", "uppercase_ratio",
             "digit_ratio", "punctuation_ratio", "instruction_keyword_count"]
