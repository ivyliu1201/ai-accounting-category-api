# Accounting Classifier A+ Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Upgrade the classifier from expense-only keyword training to income/expense transaction classification with shared n-gram features and API review signals.

**Architecture:** Convert training data to `text,type,category`, represent model classes internally as `{type}::{category}`, and centralize feature extraction in `train.py` so `main.py` and tests use the same vocabulary behavior. Keep the lightweight PyTorch linear classifier, add character n-gram features, and expose `needs_review` in API responses.

**Tech Stack:** Python, FastAPI, Pydantic, pandas, PyTorch, unittest.

---

### Task 1: Update Tests For New Data Contract

**Files:**
- Modify: `test_train.py`
- Modify: `train.py`

- [ ] **Step 1: Write failing tests**

Add tests that expect `load_training_data()` to require `text,type,category`, produce combined labels such as `expense::飲食`, reject the old schema, and split combined labels.

- [ ] **Step 2: Run tests and verify failure**

Run: `python -m unittest test_train.py`

Expected: FAIL because current `train.py` still expects `text,label`.

- [ ] **Step 3: Implement data contract helpers**

Update `train.py` to validate three columns, normalize fields, validate `type`, build combined labels, and expose a helper that splits labels back into type/category.

- [ ] **Step 4: Run tests and verify pass**

Run: `python -m unittest test_train.py`

Expected: PASS for the data contract tests.

### Task 2: Add Shared N-Gram Feature Extraction

**Files:**
- Modify: `test_train.py`
- Modify: `train.py`

- [ ] **Step 1: Write failing tests**

Add tests for normalized whitespace tokens, original text features, character n-grams, vocabulary building, and prediction-time feature extraction using known vocabulary.

- [ ] **Step 2: Run tests and verify failure**

Run: `python -m unittest test_train.py`

Expected: FAIL because current tokenizer only uses whitespace.

- [ ] **Step 3: Implement shared feature extraction**

Add `normalize_text()`, `extract_base_features()`, `extract_features()`, and update `build_vocab()` / `text_to_vector()` to use the same feature path.

- [ ] **Step 4: Run tests and verify pass**

Run: `python -m unittest test_train.py`

Expected: PASS.

### Task 3: Update API Prediction Contract

**Files:**
- Modify: `main.py`
- Modify: `test_train.py`

- [ ] **Step 1: Write failing tests**

Add tests for response formatting helpers: split label, confidence threshold, and `needs_review`.

- [ ] **Step 2: Run tests and verify failure**

Run: `python -m unittest test_train.py`

Expected: FAIL because helper functions do not exist or do not return the new shape.

- [ ] **Step 3: Implement API response changes**

Update `main.py` to import shared feature helpers from `train.py`, use checkpoint metadata, return `type`, `category`, `label`, `confidence`, `needs_review`, and `scores`.

- [ ] **Step 4: Run tests and verify pass**

Run: `python -m unittest test_train.py`

Expected: PASS.

### Task 4: Convert Training Data And Add Income Examples

**Files:**
- Modify: `training_data.csv`

- [ ] **Step 1: Convert schema**

Change CSV header to `text,type,category` and convert existing rows to `expense`.

- [ ] **Step 2: Apply classification rule corrections**

Correct rows such as `旅遊保險`, `寵物保險`, `停車月租`, `停車管理費`, `租車`, and `眼藥水`.

- [ ] **Step 3: Remove duplicate**

Remove the duplicate `書桌,家居` row.

- [ ] **Step 4: Add income examples**

Add representative examples for `薪資`, `獎金`, `投資收入`, `副業收入`, `退款`, `補助`, and `其他收入`.

- [ ] **Step 5: Validate CSV**

Run: `python -m unittest test_train.py`

Expected: PASS and no data validation errors.

### Task 5: Retrain Model And Update Docs

**Files:**
- Modify: `transaction_classifier.pth`
- Modify: `README.md`
- Modify: `docs/API_CONTRACT.md` if implementation differs from planned contract.

- [ ] **Step 1: Retrain model**

Run: `python train.py`

Expected: New `transaction_classifier.pth` includes combined label metadata and n-gram vocabulary.

- [ ] **Step 2: Update README**

Document `text,type,category`, income categories, retraining, and response shape.

- [ ] **Step 3: Run verification**

Run:

```text
python -m unittest test_train.py
python train.py --epochs 5 --output tmp_test_classifier.pth
```

Expected: PASS and successful short training.

- [ ] **Step 4: Manual API logic check**

Use direct Python calls to inspect representative predictions if importing `main.py` is safe after retraining.

Expected:

```text
今天早餐吃麥當勞 -> expense,飲食
今天收到薪水 -> income,薪資
繳停車月租 -> expense,交通
海外旅平險 -> expense,保險
```

### Task 6: Final Review

**Files:**
- Review all touched files.

- [ ] **Step 1: Inspect changed files**

Review `training_data.csv`, `train.py`, `main.py`, `test_train.py`, `README.md`, docs, and model file timestamp.

- [ ] **Step 2: Run final verification**

Run the relevant tests and training command again.

- [ ] **Step 3: Report**

Report changes, verification, risks, and next steps in Traditional Chinese.
