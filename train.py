import argparse
import math
import re
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn


DEFAULT_TRAINING_DATA_PATH = "training_data.csv"
DEFAULT_MODEL_PATH = "transaction_classifier.pth"
DEFAULT_EPOCHS = 300
DEFAULT_LEARNING_RATE = 0.05
VALID_TRANSACTION_TYPES = {"expense", "income"}
LABEL_SEPARATOR = "::"
REVIEW_THRESHOLD = 0.65
NGRAM_MIN_SIZE = 2
NGRAM_MAX_SIZE = 4
EMBEDDING_NGRAM_MIN_SIZE = 1
EMBEDDING_NGRAM_MAX_SIZE = 4
GENERIC_SINGLE_CHAR_EMBEDDING_FEATURES = {
    "買",
    "吃",
    "喝",
    "搭",
    "坐",
    "去",
    "繳",
    "付",
    "收",
    "到",
    "了",
    "的",
    "和",
    "跟",
    "花",
    "補",
}


class ExpenseClassifier(nn.Module):
    def __init__(self, vocab_size, label_count):
        super().__init__()
        self.linear = nn.Linear(vocab_size, label_count)

    def forward(self, x):
        return self.linear(x)


def load_training_data(csv_path):
    data = pd.read_csv(csv_path)

    if list(data.columns) != ["text", "type", "category"]:
        raise ValueError("training_data.csv 欄位必須固定為：text,type,category")

    data = data.dropna(subset=["text", "type", "category"]).copy()
    data["text"] = data["text"].astype(str).str.strip()
    data["type"] = data["type"].astype(str).str.strip()
    data["category"] = data["category"].astype(str).str.strip()
    data = data[(data["text"] != "") & (data["type"] != "") & (data["category"] != "")]

    invalid_types = sorted(set(data["type"]) - VALID_TRANSACTION_TYPES)
    if invalid_types:
        raise ValueError(f"training_data.csv type 只能是：expense,income；錯誤值：{invalid_types}")

    if data.empty:
        raise ValueError("training_data.csv 至少需要一筆 text,type,category 訓練資料")

    data["label"] = data.apply(lambda row: combine_label(row["type"], row["category"]), axis=1)

    rows = data.to_dict(orient="records")
    label_names = list(dict.fromkeys(data["label"].tolist()))

    return rows, label_names


def combine_label(transaction_type, category):
    return f"{transaction_type}{LABEL_SEPARATOR}{category}"


def split_combined_label(label):
    if LABEL_SEPARATOR not in label:
        raise ValueError(f"label 必須使用 type{LABEL_SEPARATOR}category 格式")

    transaction_type, category = label.split(LABEL_SEPARATOR, 1)

    if transaction_type not in VALID_TRANSACTION_TYPES or not category:
        raise ValueError(f"label 必須使用 type{LABEL_SEPARATOR}category 格式")

    return transaction_type, category


def normalize_text(text):
    return re.sub(r"\s+", " ", str(text).strip())


def extract_character_ngrams(text, min_size=NGRAM_MIN_SIZE, max_size=NGRAM_MAX_SIZE):
    compact_text = re.sub(r"\s+", "", normalize_text(text))
    features = []

    for size in range(min_size, max_size + 1):
        if len(compact_text) < size:
            continue

        for index in range(0, len(compact_text) - size + 1):
            features.append(compact_text[index:index + size])

    return features


def extract_embedding_features(text, min_size=EMBEDDING_NGRAM_MIN_SIZE, max_size=EMBEDDING_NGRAM_MAX_SIZE):
    compact_text = normalize_embedding_text(text)
    if not compact_text:
        return []

    features = []
    for size in range(min_size, max_size + 1):
        if len(compact_text) < size:
            continue
        for index in range(0, len(compact_text) - size + 1):
            token = compact_text[index:index + size]
            if size == 1 and token in GENERIC_SINGLE_CHAR_EMBEDDING_FEATURES:
                continue
            features.append(f"EMBED::{token}")

    return list(dict.fromkeys(features))


def normalize_embedding_text(text):
    normalized_text = normalize_text(text)
    normalized_text = re.sub(r"\d+(?:\.\d+)?", "", normalized_text)
    normalized_text = re.sub(r"今天|昨天|前天|明天", "", normalized_text)
    normalized_text = re.sub(r"\s+", "", normalized_text)
    return normalized_text


def extract_base_features(text):
    normalized_text = normalize_text(text)
    features = []

    if not normalized_text:
        return features

    features.append(f"FULL::{normalized_text}")

    for word in normalized_text.split():
        if word:
            features.append(f"WORD::{word}")

    for ngram in extract_character_ngrams(normalized_text):
        features.append(f"NGRAM::{ngram}")

    return list(dict.fromkeys(features))


def keyword_from_feature(feature):
    if not feature.startswith("KEYWORD::"):
        return None

    return feature.removeprefix("KEYWORD::")


def extract_features(text, known_features=None):
    normalized_text = normalize_text(text)
    features = extract_base_features(normalized_text)

    for feature in known_features or []:
        keyword = keyword_from_feature(feature)
        if keyword and keyword in normalized_text:
            features.append(feature)

    return list(dict.fromkeys(features))


def build_vocab(rows):
    keyword_features = [
        f"KEYWORD::{normalize_text(row['text'])}"
        for row in rows
        if normalize_text(row["text"])
    ]

    return build_feature_vocab(rows, keyword_features)


def build_feature_vocab(rows, keyword_features):
    vocab = []
    seen = set()

    for row in rows:
        for feature in extract_features(row["text"], known_features=keyword_features):
            if feature not in seen:
                seen.add(feature)
                vocab.append(feature)

    return vocab


def text_to_vector(text, word_to_id, known_features=None):
    vector = torch.zeros(len(word_to_id))

    for feature in extract_features(text, known_features=known_features or word_to_id.keys()):
        if feature in word_to_id:
            vector[word_to_id[feature]] = 1

    return vector


def build_embedding_index(rows):
    documents = []
    document_frequency = {}

    for row in rows:
        features = extract_embedding_features(row["text"])
        documents.append({
            "text": row["text"],
            "label": row["label"],
            "type": row["type"],
            "category": row["category"],
            "features": features,
        })
        for feature in set(features):
            document_frequency[feature] = document_frequency.get(feature, 0) + 1

    total_documents = len(documents)
    feature_idf = {
        feature: math.log((total_documents + 1) / (count + 1)) + 1
        for feature, count in document_frequency.items()
    }

    indexed_rows = []
    for document in documents:
        vector = embedding_features_to_vector(document["features"], feature_idf)
        indexed_rows.append({
            "text": document["text"],
            "label": document["label"],
            "type": document["type"],
            "category": document["category"],
            "vector": vector,
        })

    return {
        "feature_idf": feature_idf,
        "rows": indexed_rows,
        "config": {
            "type": "tfidf_char_ngram_sparse_embedding",
            "ngram_min_size": EMBEDDING_NGRAM_MIN_SIZE,
            "ngram_max_size": EMBEDDING_NGRAM_MAX_SIZE,
        },
    }


def embedding_features_to_vector(features, feature_idf):
    weights = {}
    for feature in features:
        if feature not in feature_idf:
            continue
        weights[feature] = weights.get(feature, 0.0) + feature_idf[feature]

    norm = math.sqrt(sum(weight * weight for weight in weights.values()))
    if norm == 0:
        return {}

    return {
        feature: weight / norm
        for feature, weight in weights.items()
    }


def text_to_embedding_vector(text, feature_idf):
    return embedding_features_to_vector(extract_embedding_features(text), feature_idf)


def sparse_cosine_similarity(left, right):
    if len(left) > len(right):
        left, right = right, left

    return sum(weight * right.get(feature, 0.0) for feature, weight in left.items())


def find_embedding_neighbors(text, embedding_index, limit=5):
    if not embedding_index:
        return []

    feature_idf = embedding_index.get("feature_idf") or {}
    indexed_rows = embedding_index.get("rows") or []
    query_vector = text_to_embedding_vector(text, feature_idf)
    if not query_vector:
        return []

    neighbors = []
    for row in indexed_rows:
        row_vector = row.get("vector") or {}
        similarity = sparse_cosine_similarity(query_vector, row_vector)
        if similarity <= 0:
            continue
        neighbors.append({
            "text": row["text"],
            "label": row["label"],
            "type": row["type"],
            "category": row["category"],
            "similarity": similarity,
        })

    return sorted(neighbors, key=lambda row: row["similarity"], reverse=True)[:limit]


def format_prediction(text, predicted_label, confidence, scores, review_threshold=REVIEW_THRESHOLD):
    transaction_type, category = split_combined_label(predicted_label)

    return {
        "text": text,
        "type": transaction_type,
        "category": category,
        "label": predicted_label,
        "confidence": round(float(confidence), 4),
        "needs_review": float(confidence) < review_threshold,
        "scores": {
            label: round(float(score), 4)
            for label, score in scores.items()
        },
    }


def build_checkpoint(rows, label_names, epochs=DEFAULT_EPOCHS, learning_rate=DEFAULT_LEARNING_RATE):
    vocab = build_vocab(rows)

    if not vocab:
        raise ValueError("無法從 training_data.csv 建立 vocab")

    word_to_id = {word: index for index, word in enumerate(vocab)}
    label_to_id = {label: index for index, label in enumerate(label_names)}
    id_to_label = {index: label for label, index in label_to_id.items()}

    model = ExpenseClassifier(len(vocab), len(label_names))
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    x_train = torch.stack([text_to_vector(row["text"], word_to_id, vocab) for row in rows])
    y_train = torch.tensor([label_to_id[row["label"]] for row in rows], dtype=torch.long)

    for epoch in range(1, epochs + 1):
        optimizer.zero_grad()
        output = model(x_train)
        loss = loss_fn(output, y_train)
        loss.backward()
        optimizer.step()

        if epoch == 1 or epoch % 25 == 0 or epoch == epochs:
            print(f"epoch {epoch}/{epochs} loss={loss.item():.4f}")

    return {
        "vocab": vocab,
        "word_to_id": word_to_id,
        "label_names": label_names,
        "label_to_id": label_to_id,
        "id_to_label": id_to_label,
        "feature_config": {
            "type": "full_word_keyword_char_ngram",
            "ngram_min_size": NGRAM_MIN_SIZE,
            "ngram_max_size": NGRAM_MAX_SIZE,
            "review_threshold": REVIEW_THRESHOLD,
        },
        "embedding_index": build_embedding_index(rows),
        "model_state_dict": model.state_dict(),
    }


def train(csv_path=DEFAULT_TRAINING_DATA_PATH, model_path=DEFAULT_MODEL_PATH, epochs=DEFAULT_EPOCHS):
    rows, label_names = load_training_data(csv_path)
    checkpoint = build_checkpoint(rows, label_names, epochs=epochs)

    output_path = Path(model_path)
    torch.save(checkpoint, output_path)

    print(f"本次訓練讀到的分類清單：{label_names}")
    print(f"模型檔位置：{output_path.resolve()}")

    return checkpoint


def parse_args():
    parser = argparse.ArgumentParser(description="Train expense category classifier from CSV data.")
    parser.add_argument("--data", default=DEFAULT_TRAINING_DATA_PATH, help="訓練資料 CSV 路徑")
    parser.add_argument("--output", default=DEFAULT_MODEL_PATH, help="輸出的模型檔路徑")
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS, help="訓練 epoch 數")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(csv_path=args.data, model_path=args.output, epochs=args.epochs)
