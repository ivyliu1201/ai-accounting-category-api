# Accounting Category AI API

這是一個 FastAPI + PyTorch 的記帳分類 API。API 入口是 `main.py`，模型重新訓練流程在 `train.py`。

目前支援：

- 支出分類：例如飲食、交通、保險、醫療、工具。
- 收入分類：例如薪資、獎金、投資收入、退款。
- 自然語句輸入：例如「今天早餐吃麥當勞」、「今天收到薪水」。
- 低信心回傳 `needs_review`，方便記帳軟體請使用者確認。
- 選填 `user_id`，可套用使用者自己的分類偏好。
- 多筆快速輸入可用 `/parse` 拆成多筆交易再分類。

串接格式請看 [docs/API_CONTRACT.md](docs/API_CONTRACT.md)。

## 目前資料管理狀態

目前全域模型訓練資料仍以 CSV 管理：

- `training_data.csv`：訓練來源。
- `evaluation_data.csv`：部署前評估來源。
- `transaction_classifier.pth`：訓練後模型檔。

記帳軟體 Worker 會把成功新增後的 AI 快速新增差異寫入 Supabase `ai_quick_add_feedback`。該表目前是訓練候選資料，不會直接自動寫進本專案 CSV，也不會線上更新模型。進入全域模型前需先篩選，避免新增失敗、測試資料或低品質修正污染模型。

本次部署前已加入並重新訓練的重點案例包含：

- `吃飯` -> `expense,飲食`
- `搭車` -> `expense,交通`
- `打球`、`運動`、`昨天運動300` -> `expense,運動`
- `中獎`、`中獎100` -> `income,其他收入`

## 新增或修改訓練資料

訓練資料放在 `training_data.csv`，欄位固定為：

```csv
text,type,category
早餐,expense,飲食
薪水,income,薪資
```

`type` 只能是：

```text
expense
income
```

`category` 可以新增分類名稱，不需要修改 Python 程式。例如可以新增支出分類 `醫療`、`服飾`、`投資`，或收入分類 `薪資`、`獎金`、`補助`。

建議每個 `type,category` 都準備多筆資料，並加入使用者可能輸入的自然語句，例如：

```csv
今天早餐吃麥當勞,expense,飲食
繳停車月租,expense,交通
今天收到薪水,income,薪資
ETF 配息,income,投資收入
```

## 分類邊界

新增資料時請維持以下規則：

| 規則 | 分類 |
|---|---|
| 保險商品、保費、續保、扣款 | `expense,保險` |
| 停車、租車、交通票證、加油 | `expense,交通` |
| 房租、水電瓦斯、手機、網路、信用卡、貸款 | `expense,繳費` |
| 住宿場所與住宿帳單附加費 | `expense,住宿` |
| 景點、導覽、伴手禮、旅遊用品 | `expense,旅遊` |
| 訂閱服務 | 依用途歸娛樂、學習、工具或投資 |
| 寵物醫療、美容、用品 | `expense,寵物` |
| 人用藥品、看診、醫材 | `expense,醫療` |
| 嬰幼兒專用用品與教育照護 | `expense,育兒` |

## 重新訓練模型

修改 `training_data.csv` 後執行：

```powershell
python train.py
```

訓練完成後會輸出 `transaction_classifier.pth`，並印出本次讀到的分類清單與模型檔位置。

## 評估預測品質

驗收資料放在 `evaluation_data.csv`，欄位固定為：

```csv
text,expected_type,expected_category
昨天在麥當勞買早餐,expense,飲食
公司薪轉入帳,income,薪資
```

每次修改訓練資料或重新訓練後，建議執行：

```powershell
python evaluate.py
```

輸出會包含整體正確率、各分類命中率、錯誤案例與低信心案例。

部署前至少執行：

```powershell
python -m unittest test_train.py
python train.py
python evaluate.py
```

若 `evaluate.py` 出現錯誤案例或低信心案例，不要直接部署模型；先補訓練資料或調整分類邊界。

## 啟動 API

重新訓練後，重新啟動 API：

```powershell
uvicorn main:app --reload
```

啟動後可打開：

```text
http://127.0.0.1:8000/docs
```

在 Swagger UI 中測試 `POST /predict`，範例 request：

```json
{
  "user_id": "user_123",
  "text": "今天收到薪水"
}
```

回傳格式：

```json
{
  "text": "今天收到薪水",
  "type": "income",
  "category": "薪資",
  "label": "income::薪資",
  "confidence": 0.91,
  "needs_review": false,
  "source": "model",
  "scores": {
    "income::薪資": 0.91,
    "expense::飲食": 0.01
  }
}
```

記帳軟體可以依 `needs_review` 決定是否自動帶入分類：

```text
needs_review=false：自動帶入 type/category
needs_review=true：顯示建議分類，請使用者確認
```

## 回饋修正資料

如果使用者修正模型預測結果，記帳軟體可以呼叫：

```text
POST /feedback
```

API 會把修正資料附加寫入 `feedback_data.csv`，之後可用來擴充訓練資料。

如果 request 有帶 `user_id`，API 也會更新 `user_preferences.csv`。之後同一個 `user_id` 輸入相同文字時，會優先使用該使用者的偏好分類，並在 `/predict` 回傳：

```text
source=user_preference
```

這樣可以保留全域模型，同時讓不同使用者有自己的分類習慣。

目前記帳軟體主線沒有直接呼叫本 API 的 `/feedback`；它會先把成功新增的快速新增結果寫入 Supabase `ai_quick_add_feedback`，由 Worker 即時套用個人修正規則。全域模型訓練仍透過人工或批次審核後更新 `training_data.csv`。

## 多筆快速輸入

如果使用者一次輸入多筆交易，例如：

```text
早餐吃100 搭高鐵1200 跟朋友聚會花1000
```

記帳軟體可以呼叫：

```text
POST /parse
```

範例 request：

```json
{
  "user_id": "user_123",
  "text": "早餐吃100 搭高鐵1200 跟朋友聚會花1000"
}
```

API 會用金額拆分多筆交易，並逐筆分類：

```json
{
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
      "needs_review": false,
      "needsReview": false
    },
    {
      "text": "搭高鐵",
      "sourceText": "搭高鐵1200",
      "itemText": "搭高鐵",
      "amount": 1200,
      "type": "expense",
      "category": "交通",
      "label": "expense::交通",
      "modelType": "EXPENSE",
      "modelCategory": "交通",
      "modelLabel": "expense::交通",
      "needs_review": false,
      "needsReview": false
    }
  ],
  "unparsedItems": []
}
```

目前 parser 以數字金額作為拆分邊界，因此建議每筆都包含金額。

記帳系統 Worker 串接時使用 camelCase 欄位：`sourceText`、`itemText`、`modelType`、`modelCategory`、`modelLabel`、`needsReview` 與 `unparsedItems`。舊欄位 `text`、`type`、`category`、`label`、`needs_review` 仍保留，避免既有測試或工具失效。
