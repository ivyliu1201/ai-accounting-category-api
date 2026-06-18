# Accounting Classifier Design

## Goal

Build a transaction classification API that can classify both expense and income records from free-form user text, while keeping the first implementation small enough for the current FastAPI + PyTorch project.

## Current Project Evidence

- `README.md` describes a FastAPI + PyTorch expense category API.
- `training_data.csv` currently uses `text,label`.
- `train.py` trains a linear PyTorch classifier from CSV data.
- `main.py` exposes `POST /predict` and loads `transaction_classifier.pth`.
- `train.py` and `main.py` currently use different tokenization behavior.
- Existing dependencies are `fastapi`, `uvicorn`, `torch`, `pydantic`, and `pandas`.

## Data Format

Training data should move from:

```csv
text,label
早餐,飲食
```

to:

```csv
text,type,category
早餐,expense,飲食
薪水,income,薪資
```

`type` must be one of:

- `expense`
- `income`

`category` is the user-facing accounting category.

Internally, the model may use a combined label:

```text
expense::飲食
income::薪資
```

The API response should split this back into `type` and `category`.

## Expense Classification Rules

The first implementation keeps the existing expense categories, with clearer boundary rules.

| Rule | Category |
|---|---|
| Insurance products, premiums, renewals, first payments, surcharges, catch-up payments, and insurance debit records | `expense,保險` |
| Parking, rental cars, transit, fuel, tolls, and transportation cards | `expense,交通` |
| Rent, building management fee, utilities, phone bills, internet bills, credit card bills, and loans | `expense,繳費` |
| Lodging venues and add-on charges from lodging bills | `expense,住宿` |
| Attractions, tours, souvenirs, travel supplies, and itinerary-related spending | `expense,旅遊` |
| Subscriptions are classified by service purpose | Entertainment, learning, tools, or investment |
| Pet medical care, vaccines, grooming, food, supplies, and pet-specific expenses | `expense,寵物` |
| Human medical care, medicine, medical supplies, clinics, hospitals, dentists, and exams | `expense,醫療` |
| Baby-specific supplies, childcare, kindergarten, and child lessons | `expense,育兒` |

Known data corrections implied by these rules include:

- `旅遊保險` should be `expense,保險`.
- `寵物保險` and `寵物保險費` should be `expense,保險`.
- `停車月租` and `停車管理費` should be `expense,交通`.
- `租車` should be `expense,交通`.
- `眼藥水` should be `expense,醫療`.
- The duplicate `書桌,家居` row should be removed or intentionally consolidated.

## Income Categories

The first implementation should add these income categories:

| Type | Category | Examples |
|---|---|---|
| `income` | `薪資` | 薪水、月薪、薪轉、工資 |
| `income` | `獎金` | 年終、績效獎金、三節獎金 |
| `income` | `投資收入` | 股息、配息、利息、股票獲利 |
| `income` | `副業收入` | 接案、稿費、兼職、平台收入 |
| `income` | `退款` | 退貨退款、信用卡退款、保險理賠 |
| `income` | `補助` | 政府補助、津貼、育兒補助 |
| `income` | `其他收入` | 紅包、禮金、臨時收入 |

`退款` is treated as income in the classifier for the first version. The accounting app may later decide whether to offset the original expense instead.

## Model Design

The first implementation should use an A+ model:

- Keep a lightweight PyTorch classifier.
- Use one shared feature extraction path for training and prediction.
- Add character n-gram features to improve free-form Chinese input handling.
- Add confidence thresholding so uncertain predictions can be reviewed by the user.
- Keep embedding integration as a future extension point instead of adding heavy dependencies now.

The shared feature extractor should include:

- Normalized original text.
- Whitespace-separated tokens for English words, brand names, and mixed strings.
- Known keyword matching from the training vocabulary.
- Chinese character n-grams, especially 2-4 character spans.

This improves inputs such as:

```text
今天早餐吃麥當勞
幫貓買飼料
收到薪水
繳停車月租
```

without requiring a new NLP dependency.

## Embedding Direction

Embedding is recommended as a medium-term product direction, but not as the first implementation.

Reasons:

- Current data is still small.
- Income data still needs to be added.
- Deployment location is not finalized.
- The API should first stabilize its data contract and feedback flow.

The implementation should keep boundaries clear:

```text
feature extraction -> classifier -> prediction response
```

Future embedding support can be added as:

- Embedding similarity against labeled examples.
- An embedding-based classifier.
- A hybrid flow where high-confidence rules and n-gram predictions remain available as fallbacks.

## API Design

Keep the app as a backend API that the accounting software calls.

`POST /predict` should return:

```json
{
  "text": "今天收到薪水",
  "type": "income",
  "category": "薪資",
  "label": "income::薪資",
  "confidence": 0.91,
  "needs_review": false,
  "scores": {
    "income::薪資": 0.91,
    "expense::飲食": 0.02
  }
}
```

`needs_review` should be true when confidence is below the chosen threshold. The initial threshold should be conservative, such as `0.65`, and can be tuned after manual testing.

The accounting app should:

1. Send the transaction text to `/predict`.
2. Auto-fill `type` and `category` when `needs_review` is false.
3. Show the suggested category for confirmation when `needs_review` is true.
4. Store user corrections for future retraining.

For multiple transaction input, the API supports:

```text
POST /parse
```

This endpoint uses amount boundaries to split one sentence into multiple items, then classifies each parsed item through the same prediction flow.

If the accounting app provides `user_id`, prediction should use this order:

```text
global model prediction -> exact user preference override -> final response
```

The global model remains shared across users. User-specific corrections are stored as preferences so different users can classify the same text differently without corrupting the global model.

## Feedback API

The API supports:

```text
POST /feedback
```

Example payload:

```json
{
  "text": "今天收到薪水",
  "predicted_type": "income",
  "predicted_category": "其他收入",
  "correct_type": "income",
  "correct_category": "薪資"
}
```

Feedback is stored in local `feedback_data.csv` for later review and retraining data preparation. A production feedback database is still outside the first implementation scope.

When feedback includes `user_id`, the API also upserts a local exact-text preference in `user_preferences.csv`.

## Testing Strategy

The implementation should add or update tests for:

- Loading `text,type,category` CSV files.
- Rejecting CSV files with the old or wrong schema.
- Building combined labels such as `expense::飲食`.
- Splitting predicted labels back into `type` and `category`.
- Shared feature extraction between training and prediction.
- Free-form input examples that should match known categories.
- `needs_review` behavior for low-confidence predictions.

## Non-Goals

The first implementation should not:

- Add transformer or embedding dependencies.
- Add an external AI API dependency.
- Add a production feedback database.
- Change package manager or runtime version.
- Build a mobile or offline model.
- Redesign the whole FastAPI app.

## Rollout

1. Update the data format and classification rules.
2. Add income examples.
3. Extract shared feature logic.
4. Update training and prediction to use combined labels.
5. Add confidence thresholding.
6. Retrain the model.
7. Run tests and manually verify representative free-form inputs.
