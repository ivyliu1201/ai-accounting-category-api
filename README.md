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

模型目前採 hybrid 分類流程：

- 主要分類器：PyTorch 線性分類器，使用 full text、word、keyword 與 2-4 字元 n-gram 特徵。
- 泛化輔助：`train.py` 會把訓練資料建立成 sparse embedding index，存進 `transaction_classifier.pth`。
- 預測時若模型低信心，API 會用 embedding 找相似訓練樣本輔助判斷；若模型和 embedding 同意，會提高信心分數。
- embedding 會忽略金額與相對日期詞，避免 `300`、`昨天` 這類非分類語意干擾。

記帳軟體 Worker 會把成功新增後的 AI 快速新增差異寫入 Supabase `ai_quick_add_feedback`。該表目前是訓練候選資料，不會直接自動寫進本專案 CSV，也不會線上更新模型。進入全域模型前需先篩選，避免新增失敗、測試資料或低品質修正污染模型。

本次部署前已加入並重新訓練的重點案例包含：

- `吃飯` -> `expense,飲食`
- `搭車` -> `expense,交通`
- `打球`、`運動`、`昨天運動300` -> `expense,運動`
- `中獎`、`中獎100` -> `income,其他收入`
- `買貓`、`買兩隻貓`、`買兩隻貓的罐頭` -> `expense,寵物`
- `今天吃拉麵`、`搭公車去上班`、`買設計軟體` 等跨類別泛化案例
- 飲食擴充水果、買菜、薯條、大份/小份薯條等常見口語。
- 原本較少的運動與收入類別已補強到至少 26 筆以上訓練資料。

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

目前部署前泛化評估集包含飲食、交通、日用品、娛樂、學習、工具、投資、住宿、旅遊、繳費、保險、醫療、美容、育兒、寵物、家居、治裝費、運動與收入類別。部署前目標是：

```text
errors=0
low_confidence=0
```

目前評估集共 105 筆，覆蓋使用者常見口語，例如 `買香蕉`、`買蘋果`、`買哈密瓜`、`哈密瓜`、`市場買菜`、`大份薯條`、`小份薯條`、`麥當勞薯條`、`獎金`、`收到獎金`、`羽球場地費`、`健身房月費` 與多種收入入帳描述。

部署前至少執行：

```powershell
python -m unittest test_train.py
python train.py
python evaluate.py
```

若 `evaluate.py` 出現錯誤案例或低信心案例，不要直接部署模型；先補訓練資料或調整分類邊界。

## 部署

本服務提供 `Dockerfile`，正式環境建議部署到 Cloud Run。部署前需先完成訓練與評估，確認 `transaction_classifier.pth` 是由最新 `training_data.csv` 產生：

```powershell
python -m unittest test_train.py
python train.py
python evaluate.py
```

本機可先用 Docker 驗證映像可啟動：

```powershell
docker build -t accounting-category-ai-api .
docker run --rm -p 8080:8080 accounting-category-ai-api
```

Cloud Run 部署範例：

```powershell
gcloud run deploy accounting-category-ai-api --source . --region <region> --allow-unauthenticated
```

部署後，把 Cloud Run URL 設到記帳軟體 Worker 的 `AI_CATEGORY_SERVICE_URL`。Worker 正式環境不得指向 `localhost` 或 `127.0.0.1`。

## 中文編碼

API 本身使用 FastAPI JSON response，中文會以 UTF-8 傳輸。部署後不應出現本機 PowerShell pipe 造成的 `????` 或 mojibake。若在 Windows terminal 用 `python -` 或管線手動測中文，可能是 shell 編碼問題；正式驗證請以 HTTP request、Swagger UI、前端快速新增或 `test_parse_endpoint_preserves_chinese_text` 為準。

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

`source` 可能值：

```text
model：主要分類器直接判斷。
model_embedding：主要分類器與 embedding 相似樣本同意，並用 embedding 提升信心。
embedding：主要分類器低信心且 embedding 有足夠強的相似樣本，使用 embedding 結果。
user_preference：同一 user_id 的使用者偏好規則覆蓋結果。
```

記帳軟體可以依 `needs_review` 決定是否自動帶入分類：

```text
needs_review=false：自動帶入 type/category
needs_review=true：顯示建議分類，請使用者確認
```

## 回饋修正資料

正式記帳軟體目前不直接呼叫本 API 的 `/feedback`。正式流程是：

```text
記帳 Worker -> 成功新增帳目 -> Supabase ai_quick_add_feedback -> 人工或批次審核 -> training_data.csv
```

這樣可以確保新增失敗、測試資料或低品質修正不會直接污染全域訓練資料。

`POST /feedback` 只保留給本 API 專案的本機 standalone 測試或舊工具，不作為正式記帳軟體訓練入口：

```text
POST /feedback
```

呼叫時，API 會把修正資料附加寫入本機 `feedback_data.csv`，之後可手動檢查並決定是否轉入 `training_data.csv`。

如果 request 有帶 `user_id`，API 也會更新本機 `user_preferences.csv`。之後同一個 `user_id` 輸入相同文字時，會優先使用該使用者的偏好分類，並在 `/predict` 回傳：

```text
source=user_preference
```

這樣可以保留全域模型，同時讓不同使用者有自己的分類習慣。

全域模型訓練仍透過人工或批次審核後更新 `training_data.csv`，再執行 `python train.py` 與 `python evaluate.py`。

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
