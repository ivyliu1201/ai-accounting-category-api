# Feedback Learning Design

## Goal

Define how the AI service learns from accounting app feedback without mixing model-training responsibilities into the accounting app repository.

## Repository Boundary

The repositories stay separate:

```text
C:\ivy\code\personal-accounting-app
  Owns UI, Worker API, Firebase auth, Supabase writes, and feedback capture.

C:\ivy\code\ai-accounting-category-api
  Owns model labels, parsing behavior, feedback selection, training data generation, model training, evaluation, and deployment.
```

The accounting app must not contain PyTorch training logic. The AI API must not own accounting app UI or user-facing category creation.

## Feedback Source

The accounting app stores feedback in Supabase. The AI training job reads that feedback later.

Feedback rows should include enough information for the AI side to reconstruct learning examples:

- `user_id`: Firebase uid from the accounting app.
- `quick_add_session_id`: groups rows from the same quick add input.
- `quick_add_input_text`: original natural language text entered by the user.
- `feedback_type`: `accepted`, `corrected`, `missed_by_ai`, or `rejected`.
- `source_text`: AI item source text when available.
- `item_text`: AI parsed item text when available.
- `model_label`: original AI model label when available.
- `model_type`: original model type when available.
- `model_category`: original model category when available.
- `final_type`: final transaction type submitted by the user.
- `final_category`: final accounting category submitted by the user.
- `final_amount`: final amount submitted by the user.
- `final_transaction_date`: final transaction date submitted by the user.
- `final_note`: final note submitted by the user.
- `confidence`: AI confidence when available.
- `needs_review`: AI review flag when available.
- `created_at`: feedback creation time.

## Missed By AI

`missed_by_ai` means the user manually added a transaction row during a quick add session that did not come from an AI suggestion.

Example:

```text
User input:
昨天早餐100 捷運30 買文具80

AI suggestions:
昨天早餐100
捷運30

User manually adds:
買文具80

Feedback:
feedback_type = missed_by_ai
quick_add_input_text = 昨天早餐100 捷運30 買文具80
final_category = <user selected category>
final_amount = 80
```

This feedback should teach the parser and model that an item was present but not extracted.

## Learning Pipeline

The AI training job should run these stages:

```text
1. Read feedback rows from Supabase.
2. Filter out low-value or unsafe rows.
3. Convert selected feedback into candidate training examples.
4. Merge candidate examples with curated training data.
5. Train a new model candidate.
6. Evaluate candidate model against evaluation data and previous model.
7. Deploy only if validation thresholds pass.
```

## Feedback Selection Rules

Use conservative rules before adding feedback into training:

- Include `corrected` rows when final type/category are valid and final note or source text is not empty.
- Include `missed_by_ai` rows when final type/category/amount are valid and there is enough text to infer the transaction.
- Include `accepted` rows only when confidence is high and the user submitted without modification.
- Exclude rows with empty text, invalid category, invalid amount, or unclear final result.
- Keep user-specific patterns available for personalization, but do not promote them to global training unless repeated or clearly general.

## Training Example Conversion

For `corrected` feedback:

```csv
text,type,category
<source_text or item_text>,<final_type lowercase>,<final_category>
```

For `missed_by_ai` feedback:

```csv
text,type,category
<best extracted phrase from quick_add_input_text or final_note>,<final_type lowercase>,<final_category>
```

The first implementation can use `final_note` when present, otherwise keep the whole `quick_add_input_text` as review-required training candidate. A later parser improvement can extract the exact missed phrase.

## Deployment Guardrails

Automatic deployment must not happen just because new feedback exists.

Candidate model must pass agreed validation gates, such as:

- Overall accuracy is not lower than the current deployed model.
- Important categories do not regress beyond the agreed threshold.
- `needs_review` rate does not increase sharply.
- Evaluation data size is sufficient for the decision.
- Previous model version remains available for rollback.

## Clean Structure

Recommended future AI project files:

```text
feedback_loader.py
  Reads Supabase feedback rows.

feedback_selection.py
  Applies rules for corrected, accepted, missed_by_ai, and rejected rows.

training_dataset_builder.py
  Builds training CSV or in-memory rows from curated data plus selected feedback.

train.py
  Trains a model from selected training rows.

evaluate.py
  Evaluates candidate model before deployment.
```

This keeps the existing API app readable and avoids mixing deployment, feedback selection, and model training into `main.py`.
