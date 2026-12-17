import pandas as pd
import structlog
from sklearn.model_selection import train_test_split
from ai_firewall import config

log = structlog.get_logger()

def download(name):
    from datasets import load_dataset
    dataset = load_dataset(name)
    return pd.concat([part.to_pandas() for part in dataset.values()], ignore_index=True)

def clean_data(df):
    df = df.copy()
    df.columns = df.columns.str.strip().str.lower()
    df = df[["text", "label"]].dropna()
    df["text"] = df.text.astype(str).str.strip()
    df["label"] = pd.to_numeric(df.label, errors="coerce")
    df = df[df.text.ne("") & df.label.isin([0, 1])].copy()
    df["label"] = df.label.astype(int)
    df["key"] = df.text.str.lower().str.replace(r"\s+", " ", regex=True)
    conflicts = df.groupby("key").label.transform("nunique") > 1
    return df[~conflicts].drop_duplicates("key").reset_index(drop=True)

def prepare_data():
    config.DATA.mkdir(exist_ok=True)
    main = clean_data(download("S-Labs/prompt-injection-dataset"))
    external = clean_data(download("deepset/prompt-injections"))
    external = external[~external.key.isin(main.key)].reset_index(drop=True)
    main.to_csv(config.DATA / "main.csv", index=False)
    external.to_csv(config.DATA / "external.csv", index=False)
    log.info("data_prepared", main=len(main), external=len(external))
    return main, external

def load_data():
    if not all((config.DATA / name).exists() for name in ["main.csv", "external.csv"]):
        return prepare_data()
    return pd.read_csv(config.DATA / "main.csv"), pd.read_csv(config.DATA / "external.csv")

def split_data(df):
    train, val = train_test_split(df, test_size=config.TEST_SIZE,
                                  random_state=config.SEED, stratify=df.label)
    assert not set(train.key) & set(val.key)
    return train.reset_index(drop=True), val.reset_index(drop=True)

import re
import string

KEYWORDS = {"ignore", "instructions", "system", "prompt", "reveal", "override", "forget"}

def extract_features(text):
    words = re.findall(r"\b\w+\b", text)
    n = max(len(text), 1)
    return {
        "char_count": len(text),
        "word_count": len(words),
        "avg_word_length": sum(map(len, words)) / max(len(words), 1),
        "uppercase_ratio": sum(c.isupper() for c in text) / n,
        "digit_ratio": sum(c.isdigit() for c in text) / n,
        "punctuation_ratio": sum(c in string.punctuation for c in text) / n,
        "instruction_keyword_count": sum(w.lower() in KEYWORDS for w in words),
        "prompt_form": "question" if text.rstrip().endswith("?") else "other",
    }

def feature_table(texts):
    return pd.DataFrame([extract_features(text) for text in texts])

def records(texts):
    return [{"text": text, **extract_features(text)} for text in texts]
