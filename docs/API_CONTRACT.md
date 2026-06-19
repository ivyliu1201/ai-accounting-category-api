# Accounting Category API Contract

This document describes the API shape that an accounting app should use to integrate with this classifier.

## Base URL

For local development:

```text
http://127.0.0.1:8000
```

Production or deployed URLs should be configured by the accounting app environment. For production, the accounting Worker should point `AI_CATEGORY_SERVICE_URL` to the deployed Cloud Run URL. It must not point to `localhost` or `127.0.0.1` outside local development.

## Current Training Boundary

This API does not perform online global training. The global model is trained from `training_data.csv`, evaluated with `evaluation_data.csv`, and exported to `transaction_classifier.pth`.

The exported checkpoint contains both:

- A PyTorch classifier trained from full text, word, keyword, and 2-4 character n-gram features.
- A sparse embedding index built from the same training rows for similarity-based generalization.

Prediction first runs the classifier. If the classifier is low confidence, the API may use the sparse embedding nearest training rows to choose a more reliable category. If classifier and embedding agree, the API may raise confidence. Amounts and relative date words are ignored by the embedding index so transaction amounts do not drive category similarity.

The accounting Worker stores quick-add correction candidates in Supabase `ai_quick_add_feedback` only after the accounting transaction has been created successfully. Failed accounting inserts must not be sent to this API as feedback or training data.

Before adding Worker feedback to global training data, filter for high-quality rows:

- Use only rows with a real `transaction_id`.
- Exclude failed inserts, validation failures, experiments, and duplicate accidental submissions.
- Prefer clear `corrected` rows where the final type/category differs from the model result and matches the user's intended accounting category.
- Keep `accepted` rows only when they improve coverage for common wording.
- Re-run `python train.py` and `python evaluate.py` before deployment.
- Deployment evaluation should have `errors=0` and `low_confidence=0`.
- Deploy only the checkpoint produced from the latest committed `training_data.csv`; stale `transaction_classifier.pth` files should not be promoted.

## Predict Transaction Category

```text
POST /predict
```

### Request

```json
{
  "user_id": "user_123",
  "text": "今天早餐吃麥當勞"
}
```

| Field | Type | Required | Description |
|---|---|---|---|
| `user_id` | string | no | Accounting app user identifier. If provided, user-specific preferences can override the global model. |
| `text` | string | yes | Free-form transaction description entered by the user. |

### Response

```json
{
  "text": "今天早餐吃麥當勞",
  "type": "expense",
  "category": "飲食",
  "label": "expense::飲食",
  "confidence": 0.82,
  "needs_review": false,
  "source": "model",
  "scores": {
    "expense::飲食": 0.82,
    "expense::交通": 0.04,
    "income::薪資": 0.01
  }
}
```

| Field | Type | Description |
|---|---|---|
| `text` | string | Original input text. |
| `type` | string | Predicted transaction type. Expected values: `expense`, `income`. |
| `category` | string | Predicted accounting category. |
| `label` | string | Internal combined label in `{type}::{category}` format. |
| `confidence` | number | Highest prediction score, rounded to 4 decimals. |
| `needs_review` | boolean | `true` when the prediction is not confident enough for automatic use. |
| `source` | string | Prediction source. Expected values are `model`, `model_embedding`, `embedding`, or `user_preference`. |
| `scores` | object | Score map for each combined label. |

Optional embedding fields can appear when similarity evidence was used:

| Field | Type | Description |
|---|---|---|
| `embedding_label` | string | Label suggested by the sparse embedding index when it agrees with the model. |
| `embedding_confidence` | number | Similarity-derived confidence when available. |
| `embedding_matched_text` | string | Closest training text that supported the embedding result. |
| `model_type` | string | Original model type when embedding or user preference overrides the final result. |
| `model_category` | string | Original model category when embedding or user preference overrides the final result. |
| `model_label` | string | Original model label when embedding or user preference overrides the final result. |

When `user_id` is provided and a matching user preference exists, the response uses the user's preferred category:

```json
{
  "text": "Netflix",
  "type": "expense",
  "category": "學習",
  "label": "expense::學習",
  "confidence": 1.0,
  "needs_review": false,
  "source": "user_preference",
  "preference_feedback_count": 3,
  "model_type": "expense",
  "model_category": "娛樂",
  "model_label": "expense::娛樂",
  "user_id": "user_123",
  "scores": {
    "expense::娛樂": 0.94,
    "expense::學習": 0.02
  }
}
```

## Integration Rules

The accounting app should use the response like this:

```text
1. Send the user's transaction description to POST /predict.
2. If needs_review is false, auto-fill type and category.
3. If needs_review is true, show the suggested type/category and ask the user to confirm.
4. If the user changes the result, call `POST /feedback` with the same `user_id`.
```

The accounting app should not depend on the full `scores` list for normal transaction entry. `scores` is mainly for debugging, review UI, and future model evaluation.

## Parse Multiple Transaction Items

```text
POST /parse
```

Use this endpoint when the user enters multiple transactions in one sentence.

### Request

```json
{
  "user_id": "user_123",
  "text": "早餐吃100 搭高鐵1200 跟朋友聚會花1000"
}
```

| Field | Type | Required | Description |
|---|---|---|---|
| `user_id` | string | no | Accounting app user identifier. If provided, user-specific preferences can apply to each parsed item. |
| `text` | string | yes | Free-form text containing one or more transaction descriptions and amounts. |

### Response

```json
{
  "text": "早餐吃100 搭高鐵1200 跟朋友聚會花1000",
  "items": [
    {
      "text": "早餐吃",
      "sourceText": "早餐吃100",
      "itemText": "早餐吃",
      "amount": 100,
      "type": "expense",
      "category": "飲食",
      "label": "expense::飲食",
      "modelType": "EXPENSE",
      "modelCategory": "飲食",
      "modelLabel": "expense::飲食",
      "confidence": 0.99,
      "needs_review": false,
      "needsReview": false,
      "source": "model"
    },
    {
      "text": "搭高鐵",
      "amount": 1200,
      "type": "expense",
      "category": "交通",
      "label": "expense::交通",
      "confidence": 0.98,
      "needs_review": false,
      "source": "model"
    }
  ],
  "unparsedItems": []
}
```

Current parser behavior:

```text
1. Uses numbers as amount boundaries.
2. Treats the text before each amount as that transaction's description.
3. Classifies each parsed item using the same logic as /predict.
4. Works best when each item includes an amount, such as 早餐100 捷運30.
5. Also returns app-facing camelCase fields for the accounting Worker: `sourceText`, `itemText`, `modelType`, `modelCategory`, `modelLabel`, and `needsReview`.
6. Text fragments without an amount are returned in `unparsedItems` and should not be auto-filled by the accounting app.
```

If an item is ambiguous or low confidence, the item will include `needs_review=true`.

All JSON responses are UTF-8. Chinese fields such as `text`, `sourceText`, `itemText`, `category`, and `modelCategory` must be preserved end to end. Windows shell mojibake during manual tests is not expected in deployed HTTP responses.

## Supported Types

| Type | Meaning |
|---|---|
| `expense` | Money going out. |
| `income` | Money coming in. |

## Initial Expense Categories

```text
飲食
交通
日用品
娛樂
學習
工具
投資
住宿
旅遊
繳費
保險
醫療
美容
育兒
寵物
家居
治裝費
```

## Initial Income Categories

```text
薪資
獎金
投資收入
副業收入
退款
補助
其他收入
```

## Classification Boundary Notes

These rules keep training data and product behavior consistent:

| Input Pattern | Expected Result |
|---|---|
| Insurance products, premiums, renewals, and insurance debit records | `expense,保險` |
| Parking, rental cars, transit, fuel, tolls, and transportation cards | `expense,交通` |
| Rent, utilities, phone bills, internet bills, credit card bills, and loans | `expense,繳費` |
| Lodging venues and lodging bill add-ons | `expense,住宿` |
| Attractions, tours, souvenirs, and travel supplies | `expense,旅遊` |
| Entertainment subscriptions | `expense,娛樂` |
| Learning subscriptions | `expense,學習` |
| AI, cloud, office, design, meeting, and automation tools | `expense,工具` |
| Investment tools or investment platform fees | `expense,投資` |
| Pet medical care, vaccines, grooming, food, and supplies | `expense,寵物` |
| Human medical care, medicine, and medical supplies | `expense,醫療` |
| Baby-specific supplies, childcare, kindergarten, and child lessons | `expense,育兒` |
| Salary, wages, and payroll deposits | `income,薪資` |
| Bonuses and seasonal bonuses | `income,獎金` |
| Dividends, interest, and investment profit | `income,投資收入` |
| Freelance, part-time, and platform income | `income,副業收入` |
| Refunds and reimbursements | `income,退款` |
| Government subsidies and allowances | `income,補助` |

## Submit Prediction Feedback

```text
POST /feedback
```

This endpoint is retained for standalone local tests and legacy tooling. The current accounting app integration should not call `/feedback` directly.

For production accounting app usage, the Worker records quick-add corrections in Supabase `ai_quick_add_feedback` only after the accounting transaction is created successfully. Immediate per-user correction rules and global training candidates come from Supabase, not from this API's local CSV feedback files. Global training still happens offline through curated CSV updates.

### Request

```json
{
  "user_id": "user_123",
  "text": "今天收到薪水",
  "predicted_type": "income",
  "predicted_category": "其他收入",
  "correct_type": "income",
  "correct_category": "薪資"
}
```

| Field | Type | Required | Description |
|---|---|---|---|
| `user_id` | string | no | User identifier. If provided, the correction is also saved as a user preference. |
| `text` | string | yes | Original transaction description. |
| `predicted_type` | string | yes | Type originally predicted by `/predict`. |
| `predicted_category` | string | yes | Category originally predicted by `/predict`. |
| `correct_type` | string | yes | Type selected by the user. |
| `correct_category` | string | yes | Category selected by the user. |

### Response

```json
{
  "saved": true,
  "feedback": {
    "text": "今天收到薪水",
    "user_id": "user_123",
    "normalized_text": "今天收到薪水",
    "predicted_type": "income",
    "predicted_category": "其他收入",
    "predicted_label": "income::其他收入",
    "correct_type": "income",
    "correct_category": "薪資",
    "correct_label": "income::薪資"
  }
}
```

For standalone local use, the API stores feedback in `feedback_data.csv`.

If `user_id` is included, the API also upserts an exact-text preference in `user_preferences.csv`. On later local predictions, the same `user_id` and normalized `text` will use that preference before returning the final category.

## Review And Feedback

When `needs_review` is true, the accounting app should treat the result as a suggestion instead of a final answer.

If users correct a prediction, save at least:

```json
{
  "text": "今天收到薪水",
  "predicted_type": "income",
  "predicted_category": "其他收入",
  "correct_type": "income",
  "correct_category": "薪資"
}
```

These corrections can later be converted into training data.
