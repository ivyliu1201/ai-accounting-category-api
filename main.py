import csv
import re
from pathlib import Path
from typing import Literal

# FastAPI：用來建立 API 服務
from fastapi import FastAPI

# Pydantic：用來定義 API 接收的資料格式
from pydantic import BaseModel

# PyTorch：用來載入模型、做 Tensor 運算與預測
import torch
import torch.nn as nn

from train import REVIEW_THRESHOLD, combine_label, find_embedding_neighbors, format_prediction, normalize_text, text_to_vector


# 建立 FastAPI 應用程式
# title 會顯示在 /docs 文件頁面上
app = FastAPI(title="Expense Category AI API")
MODEL_PATH = "transaction_classifier.pth"
FEEDBACK_DATA_PATH = "feedback_data.csv"
USER_PREFERENCES_PATH = "user_preferences.csv"
PREFERENCE_FIELDS = ["user_id", "normalized_text", "text", "type", "category", "label", "feedback_count"]


# 讀取你從 Colab 下載下來的 PyTorch 模型檔
# map_location="cpu" 表示就算模型原本在 GPU 訓練，也改用 CPU 載入
checkpoint = torch.load(
    MODEL_PATH,
    map_location="cpu"
)


# 從模型檔中取出訓練時用到的資料
# 這些東西必須跟訓練時一致，否則模型會看不懂輸入
vocab = checkpoint["vocab"]              # 訓練時建立的詞彙表
word_to_id = checkpoint["word_to_id"]    # 詞 → 數字位置 的對照表
label_names = checkpoint["label_names"]  # 訓練時建立的分類名稱清單
id_to_label = checkpoint["id_to_label"]  # 數字 → 分類名稱 的對照表
review_threshold = checkpoint.get("feature_config", {}).get("review_threshold", REVIEW_THRESHOLD)
embedding_index = checkpoint.get("embedding_index")
EMBEDDING_OVERRIDE_MIN_SCORE = 0.55
EMBEDDING_OVERRIDE_MARGIN = 0.08


# 定義模型結構
# 這裡必須跟 Colab 訓練時的 ExpenseClassifier 長一樣
class ExpenseClassifier(nn.Module):
    def __init__(self, vocab_size, label_count):
        super().__init__()

        # 線性層：
        # 輸入大小 = 詞彙數量
        # 輸出大小 = 分類數量
        self.linear = nn.Linear(vocab_size, label_count)

    def forward(self, x):
        # 定義資料進入模型後要怎麼計算
        return self.linear(x)


# 建立模型物件
model = ExpenseClassifier(len(vocab), len(label_names))

# 把訓練好的參數載入模型
model.load_state_dict(checkpoint["model_state_dict"])

# 切換成「預測模式」
# 這代表現在不是訓練，不會更新模型參數
model.eval()


# 定義 /predict API 接收的 JSON 格式
# 前端或測試工具要送：
# {
#   "text": "買衛生紙"
# }
class PredictRequest(BaseModel):
    text: str
    user_id: str | None = None


class ParseRequest(BaseModel):
    text: str
    user_id: str | None = None


class FeedbackRequest(BaseModel):
    user_id: str | None = None
    text: str
    predicted_type: Literal["expense", "income"]
    predicted_category: str
    correct_type: Literal["expense", "income"]
    correct_category: str


# 把文字轉成模型看得懂的數字向量
def request_text_to_vector(text):
    # 建立一個全 0 的向量
    # 長度等於詞彙表大小
    return text_to_vector(text, word_to_id, vocab)


def clean_transaction_text(text):
    return re.sub(r"^[\s,，、;；/]+|[\s,，、;；/]+$", "", text).strip()


def parse_amount(value):
    amount = float(value)

    if amount.is_integer():
        return int(amount)

    return amount


def parse_transaction_text(text):
    parsed_items, _ = parse_transaction_segments(text)
    return [
        {
            "text": item["text"],
            "amount": item["amount"],
        }
        for item in parsed_items
    ]


def parse_transaction_segments(text):
    normalized_text = normalize_text(text)
    matches = list(re.finditer(r"(?P<description>.*?)(?P<amount>\d+(?:\.\d+)?)(?:\s*元)?", normalized_text))
    items = []
    last_match_end = 0

    for match in matches:
        description = clean_transaction_text(match.group("description"))
        last_match_end = match.end()

        if not description:
            continue

        amount = parse_amount(match.group("amount"))
        items.append({
            "text": description,
            "sourceText": f"{description}{amount}",
            "amount": amount,
        })

    trailing_text = clean_transaction_text(normalized_text[last_match_end:]) if matches else clean_transaction_text(normalized_text)
    unparsed_items = [trailing_text] if trailing_text else []

    return items, unparsed_items


# 首頁 API
# 用來確認服務有沒有正常啟動
@app.get("/")
def home():
    return {
        "message": "Expense Category AI API is running",
        "categories": label_names
    }


def ensure_parent_directory(path):
    output_path = Path(path)
    if output_path.parent != Path("."):
        output_path.parent.mkdir(parents=True, exist_ok=True)


def read_csv_rows(path):
    input_path = Path(path)
    if not input_path.exists() or input_path.stat().st_size == 0:
        return []

    with input_path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def write_csv_rows(path, fieldnames, rows):
    output_path = Path(path)
    if output_path.parent != Path("."):
        output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def find_user_preference(user_id, text, preference_path=USER_PREFERENCES_PATH):
    if not user_id:
        return None

    normalized_text = normalize_text(text)

    for row in read_csv_rows(preference_path):
        if row.get("user_id") == user_id and row.get("normalized_text") == normalized_text:
            return row

    return None


def upsert_user_preference(feedback, preference_path=USER_PREFERENCES_PATH):
    if not feedback.user_id:
        return None

    normalized_text = normalize_text(feedback.text)
    rows = read_csv_rows(preference_path)
    preference_row = {
        "user_id": feedback.user_id.strip(),
        "normalized_text": normalized_text,
        "text": feedback.text.strip(),
        "type": feedback.correct_type,
        "category": feedback.correct_category.strip(),
        "label": combine_label(feedback.correct_type, feedback.correct_category.strip()),
        "feedback_count": "1",
    }

    updated = False
    for row in rows:
        if row.get("user_id") == preference_row["user_id"] and row.get("normalized_text") == normalized_text:
            existing_count = int(row.get("feedback_count") or 0)
            row.update(preference_row)
            row["feedback_count"] = str(existing_count + 1)
            updated = True
            break

    if not updated:
        rows.append(preference_row)

    write_csv_rows(preference_path, PREFERENCE_FIELDS, rows)

    return preference_row


def append_feedback(feedback, feedback_path=FEEDBACK_DATA_PATH, preference_path=USER_PREFERENCES_PATH):
    output_path = Path(feedback_path)
    if output_path.parent != Path("."):
        output_path.parent.mkdir(parents=True, exist_ok=True)

    row = {
        "user_id": (feedback.user_id or "").strip(),
        "normalized_text": normalize_text(feedback.text),
        "text": feedback.text.strip(),
        "predicted_type": feedback.predicted_type,
        "predicted_category": feedback.predicted_category.strip(),
        "predicted_label": combine_label(feedback.predicted_type, feedback.predicted_category.strip()),
        "correct_type": feedback.correct_type,
        "correct_category": feedback.correct_category.strip(),
        "correct_label": combine_label(feedback.correct_type, feedback.correct_category.strip()),
    }

    file_exists = output_path.exists() and output_path.stat().st_size > 0

    with output_path.open("a", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(row.keys()), lineterminator="\n")

        if not file_exists:
            writer.writeheader()

        writer.writerow(row)

    upsert_user_preference(feedback, preference_path)

    return row


def build_model_prediction(req):
    vector = request_text_to_vector(req.text)

    with torch.no_grad():
        output = model(vector)
        probabilities = torch.softmax(output, dim=0)

    predicted_id = torch.argmax(probabilities).item()
    predicted_label = id_to_label[predicted_id]
    confidence = probabilities[predicted_id].item()
    scores = {
        id_to_label[i]: round(prob.item(), 4)
        for i, prob in enumerate(probabilities)
    }

    result = format_prediction(
        text=req.text,
        predicted_label=predicted_label,
        confidence=confidence,
        scores=scores,
        review_threshold=review_threshold,
    )
    result["source"] = "model"

    return result


def build_embedding_prediction(text):
    neighbors = find_embedding_neighbors(text, embedding_index, limit=5)
    if not neighbors:
        return None

    score_by_label = {}
    best_neighbor_by_label = {}
    for neighbor in neighbors:
        label = neighbor["label"]
        score_by_label[label] = score_by_label.get(label, 0.0) + neighbor["similarity"]
        if label not in best_neighbor_by_label or neighbor["similarity"] > best_neighbor_by_label[label]["similarity"]:
            best_neighbor_by_label[label] = neighbor

    ranked_labels = sorted(score_by_label.items(), key=lambda item: item[1], reverse=True)
    if not ranked_labels:
        return None

    top_label, top_score = ranked_labels[0]
    second_score = ranked_labels[1][1] if len(ranked_labels) > 1 else 0.0
    if top_score < EMBEDDING_OVERRIDE_MIN_SCORE or top_score - second_score < EMBEDDING_OVERRIDE_MARGIN:
        return None

    transaction_type, category = top_label.split("::", 1)
    return {
        "type": transaction_type,
        "category": category,
        "label": top_label,
        "confidence": min(1.0, top_score),
        "neighbors": neighbors,
        "matched_text": best_neighbor_by_label[top_label]["text"],
        "score": top_score,
    }


def apply_embedding_prediction(model_result, embedding_result):
    if not embedding_result:
        return model_result

    if embedding_result["label"] == model_result["label"]:
        confidence = max(float(model_result["confidence"]), float(embedding_result["confidence"]))
        return {
            **model_result,
            "confidence": round(confidence, 4),
            "needs_review": confidence < review_threshold,
            "source": "model_embedding",
            "embedding_label": embedding_result["label"],
            "embedding_confidence": round(float(embedding_result["confidence"]), 4),
            "embedding_matched_text": embedding_result["matched_text"],
        }

    if not model_result["needs_review"]:
        return model_result

    return {
        **model_result,
        "type": embedding_result["type"],
        "category": embedding_result["category"],
        "label": embedding_result["label"],
        "confidence": round(float(embedding_result["confidence"]), 4),
        "needs_review": False,
        "source": "embedding",
        "model_type": model_result["type"],
        "model_category": model_result["category"],
        "model_label": model_result["label"],
        "model_confidence": model_result["confidence"],
        "embedding_matched_text": embedding_result["matched_text"],
    }


def apply_user_preference(model_result, user_id, preference):
    if not preference:
        return model_result

    return {
        **model_result,
        "type": preference["type"],
        "category": preference["category"],
        "label": preference["label"],
        "confidence": 1.0,
        "needs_review": False,
        "source": "user_preference",
        "preference_feedback_count": int(preference.get("feedback_count") or 0),
        "model_type": model_result["type"],
        "model_category": model_result["category"],
        "model_label": model_result["label"],
        "user_id": user_id,
    }


def predict_transaction(req, preference_path=USER_PREFERENCES_PATH):
    model_result = build_model_prediction(req)
    model_result = apply_embedding_prediction(model_result, build_embedding_prediction(req.text))
    preference = find_user_preference(req.user_id, req.text, preference_path)

    return apply_user_preference(model_result, req.user_id, preference)


def parse_transactions(req, preference_path=USER_PREFERENCES_PATH):
    parsed_items, unparsed_items = parse_transaction_segments(req.text)
    classified_items = []

    for item in parsed_items:
        prediction = predict_transaction(
            PredictRequest(text=item["text"], user_id=req.user_id),
            preference_path=preference_path,
        )
        model_type = prediction.get("model_type", prediction["type"])
        model_category = prediction.get("model_category", prediction["category"])
        model_label = prediction.get("model_label", prediction["label"])
        classified_items.append({
            **prediction,
            "sourceText": item["sourceText"],
            "itemText": item["text"],
            "amount": item["amount"],
            "modelType": model_type.upper(),
            "modelCategory": model_category,
            "modelLabel": model_label,
            "needsReview": prediction["needs_review"],
        })

    return {
        "text": req.text,
        "items": classified_items,
        "unparsedItems": unparsed_items,
    }


# 預測分類 API
# 使用者送一段消費描述，模型回傳預測分類與信心分數
@app.post("/predict")
def predict(req: PredictRequest):
    return predict_transaction(req)


@app.post("/parse")
def parse(req: ParseRequest):
    return parse_transactions(req)


@app.post("/feedback")
def feedback(req: FeedbackRequest):
    saved = append_feedback(req)

    return {
        "saved": True,
        "feedback": saved,
    }
