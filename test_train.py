import os
import csv
import tempfile
import unittest


class TrainScriptTests(unittest.TestCase):
    def write_csv(self, content):
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="", delete=False, suffix=".csv") as file:
            file.write(content)
            return file.name

    def test_load_training_data_uses_type_and_category_contract(self):
        import train

        csv_path = self.write_csv(
            "text,type,category\n"
            "早餐,expense,飲食\n"
            "薪水,income,薪資\n"
            "午餐,expense,飲食\n"
        )

        try:
            rows, label_names = train.load_training_data(csv_path)
        finally:
            os.remove(csv_path)

        self.assertEqual(label_names, ["expense::飲食", "income::薪資"])
        self.assertEqual(rows[0], {"text": "早餐", "type": "expense", "category": "飲食", "label": "expense::飲食"})
        self.assertEqual(rows[1]["label"], "income::薪資")

    def test_load_training_data_rejects_old_schema(self):
        import train

        csv_path = self.write_csv("text,label\n早餐,飲食\n")

        try:
            with self.assertRaisesRegex(ValueError, "text,type,category"):
                train.load_training_data(csv_path)
        finally:
            os.remove(csv_path)

    def test_load_training_data_rejects_unknown_type(self):
        import train

        csv_path = self.write_csv("text,type,category\n薪水,revenue,薪資\n")

        try:
            with self.assertRaisesRegex(ValueError, "type"):
                train.load_training_data(csv_path)
        finally:
            os.remove(csv_path)

    def test_split_combined_label_returns_type_and_category(self):
        import train

        self.assertEqual(train.split_combined_label("income::薪資"), ("income", "薪資"))

    def test_extract_base_features_includes_normalized_text_words_and_ngrams(self):
        import train

        features = train.extract_base_features(" 今天早餐 吃 麥當勞 ")

        self.assertIn("FULL::今天早餐 吃 麥當勞", features)
        self.assertIn("WORD::今天早餐", features)
        self.assertIn("WORD::麥當勞", features)
        self.assertNotIn("NGRAM::麥", features)
        self.assertIn("NGRAM::早餐", features)
        self.assertIn("NGRAM::麥當勞", features)

    def test_extract_features_adds_known_keyword_matches(self):
        import train

        known_features = ["KEYWORD::早餐", "KEYWORD::麥當勞", "KEYWORD::薪水"]
        features = train.extract_features("今天早餐吃麥當勞", known_features=known_features)

        self.assertIn("KEYWORD::早餐", features)
        self.assertIn("KEYWORD::麥當勞", features)
        self.assertNotIn("KEYWORD::薪水", features)

    def test_build_checkpoint_contains_combined_label_metadata(self):
        import train

        rows = [
            {"text": "早餐", "type": "expense", "category": "飲食", "label": "expense::飲食"},
            {"text": "捷運", "type": "expense", "category": "交通", "label": "expense::交通"},
            {"text": "薪水", "type": "income", "category": "薪資", "label": "income::薪資"},
        ]
        checkpoint = train.build_checkpoint(rows, ["expense::飲食", "expense::交通", "income::薪資"], epochs=1)

        self.assertEqual(checkpoint["label_names"], ["expense::飲食", "expense::交通", "income::薪資"])
        self.assertEqual(checkpoint["label_to_id"], {"expense::飲食": 0, "expense::交通": 1, "income::薪資": 2})
        self.assertEqual(checkpoint["id_to_label"], {0: "expense::飲食", 1: "expense::交通", 2: "income::薪資"})
        self.assertIn("feature_config", checkpoint)
        self.assertIn("embedding_index", checkpoint)
        self.assertIn("vocab", checkpoint)
        self.assertIn("word_to_id", checkpoint)
        self.assertIn("model_state_dict", checkpoint)

    def test_embedding_neighbors_find_semantically_related_pet_text(self):
        import train

        rows = [
            {"text": "貓咪用品", "type": "expense", "category": "寵物", "label": "expense::寵物"},
            {"text": "貓玩具", "type": "expense", "category": "寵物", "label": "expense::寵物"},
            {"text": "買外套", "type": "expense", "category": "治裝費", "label": "expense::治裝費"},
        ]
        embedding_index = train.build_embedding_index(rows)

        neighbors = train.find_embedding_neighbors("買兩隻貓", embedding_index, limit=3)

        self.assertEqual(neighbors[0]["label"], "expense::寵物")
        self.assertGreater(neighbors[0]["similarity"], 0)

    def test_embedding_features_ignore_amounts_and_relative_dates(self):
        import train

        features = train.extract_embedding_features("昨天吃飯300")

        self.assertIn("EMBED::吃飯", features)
        self.assertNotIn("EMBED::300", features)
        self.assertFalse(any("昨天" in feature for feature in features))

    def test_format_prediction_marks_low_confidence_for_review(self):
        import train

        result = train.format_prediction(
            text="未知消費",
            predicted_label="expense::飲食",
            confidence=0.5,
            scores={"expense::飲食": 0.5, "income::薪資": 0.5},
            review_threshold=0.65,
        )

        self.assertEqual(result["type"], "expense")
        self.assertEqual(result["category"], "飲食")
        self.assertEqual(result["label"], "expense::飲食")
        self.assertTrue(result["needs_review"])

    def test_default_model_path_describes_transaction_classifier(self):
        import train

        self.assertEqual(train.DEFAULT_MODEL_PATH, "transaction_classifier.pth")

    def test_default_training_data_uses_new_contract_and_income_examples(self):
        import train

        rows, label_names = train.load_training_data("training_data.csv")

        self.assertIn("expense::飲食", label_names)
        self.assertIn("income::薪資", label_names)
        self.assertIn("income::投資收入", label_names)
        self.assertTrue(all(set(row) == {"text", "type", "category", "label"} for row in rows))
        self.assertEqual(
            [row for row in rows if row["text"] == "旅遊保險"][0]["label"],
            "expense::保險",
        )
        self.assertEqual(
            [row for row in rows if row["text"] == "停車月租"][0]["label"],
            "expense::交通",
        )
        self.assertEqual(
            [row for row in rows if row["text"] == "眼藥水"][0]["label"],
            "expense::醫療",
        )

    def test_default_training_data_has_no_duplicate_rows(self):
        import train

        rows, _ = train.load_training_data("training_data.csv")
        row_keys = [(row["text"], row["type"], row["category"]) for row in rows]

        self.assertEqual(len(row_keys), len(set(row_keys)))

    def test_predict_endpoint_returns_new_api_contract(self):
        import main

        result = main.predict(main.PredictRequest(text="今天早餐吃麥當勞"))

        self.assertEqual(result["text"], "今天早餐吃麥當勞")
        self.assertIn(result["type"], ["expense", "income"])
        self.assertIn("category", result)
        self.assertIn("label", result)
        self.assertIn("confidence", result)
        self.assertIn("needs_review", result)
        self.assertIn("scores", result)

    def test_append_feedback_writes_correction_csv(self):
        import main

        with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="", delete=False, suffix=".csv") as file:
            feedback_path = file.name

        os.remove(feedback_path)

        try:
            request = main.FeedbackRequest(
                text="今天收到薪水",
                predicted_type="income",
                predicted_category="其他收入",
                correct_type="income",
                correct_category="薪資",
            )

            saved = main.append_feedback(request, feedback_path)

            with open(feedback_path, encoding="utf-8", newline="") as file:
                rows = list(csv.DictReader(file))
        finally:
            if os.path.exists(feedback_path):
                os.remove(feedback_path)

        self.assertEqual(saved["correct_label"], "income::薪資")
        self.assertEqual(rows[0]["text"], "今天收到薪水")
        self.assertEqual(rows[0]["predicted_label"], "income::其他收入")
        self.assertEqual(rows[0]["correct_label"], "income::薪資")

    def test_append_feedback_with_user_id_writes_user_preference(self):
        import main

        with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="", delete=False, suffix=".csv") as feedback_file:
            feedback_path = feedback_file.name
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="", delete=False, suffix=".csv") as preference_file:
            preference_path = preference_file.name

        os.remove(feedback_path)
        os.remove(preference_path)

        try:
            request = main.FeedbackRequest(
                user_id="user_1",
                text="Netflix",
                predicted_type="expense",
                predicted_category="娛樂",
                correct_type="expense",
                correct_category="學習",
            )

            saved = main.append_feedback(request, feedback_path, preference_path)

            with open(preference_path, encoding="utf-8", newline="") as file:
                preference_rows = list(csv.DictReader(file))
        finally:
            for path in [feedback_path, preference_path]:
                if os.path.exists(path):
                    os.remove(path)

        self.assertEqual(saved["user_id"], "user_1")
        self.assertEqual(saved["correct_label"], "expense::學習")
        self.assertEqual(preference_rows[0]["user_id"], "user_1")
        self.assertEqual(preference_rows[0]["normalized_text"], "Netflix")
        self.assertEqual(preference_rows[0]["label"], "expense::學習")
        self.assertEqual(preference_rows[0]["feedback_count"], "1")

    def test_user_preference_overrides_model_prediction(self):
        import main

        with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="", delete=False, suffix=".csv") as preference_file:
            preference_path = preference_file.name

        try:
            with open(preference_path, "w", encoding="utf-8", newline="") as file:
                writer = csv.DictWriter(
                    file,
                    fieldnames=["user_id", "normalized_text", "text", "type", "category", "label", "feedback_count"],
                    lineterminator="\n",
                )
                writer.writeheader()
                writer.writerow({
                    "user_id": "user_1",
                    "normalized_text": "Netflix",
                    "text": "Netflix",
                    "type": "expense",
                    "category": "學習",
                    "label": "expense::學習",
                    "feedback_count": "3",
                })

            result = main.predict_transaction(
                main.PredictRequest(user_id="user_1", text="Netflix"),
                preference_path=preference_path,
            )
        finally:
            if os.path.exists(preference_path):
                os.remove(preference_path)

        self.assertEqual(result["type"], "expense")
        self.assertEqual(result["category"], "學習")
        self.assertEqual(result["label"], "expense::學習")
        self.assertEqual(result["source"], "user_preference")
        self.assertIn("model_label", result)

    def test_evaluate_predictions_summarizes_accuracy_and_errors(self):
        import evaluate

        cases = [
            {"text": "早餐", "expected_type": "expense", "expected_category": "飲食"},
            {"text": "薪水", "expected_type": "income", "expected_category": "薪資"},
            {"text": "Netflix", "expected_type": "expense", "expected_category": "學習"},
        ]
        predictions = [
            {"text": "早餐", "type": "expense", "category": "飲食", "confidence": 0.9, "needs_review": False},
            {"text": "薪水", "type": "income", "category": "薪資", "confidence": 0.8, "needs_review": False},
            {"text": "Netflix", "type": "expense", "category": "娛樂", "confidence": 0.7, "needs_review": False},
        ]

        summary = evaluate.summarize_results(cases, predictions)

        self.assertEqual(summary["total"], 3)
        self.assertEqual(summary["correct"], 2)
        self.assertAlmostEqual(summary["accuracy"], 0.6667)
        self.assertEqual(len(summary["errors"]), 1)
        self.assertEqual(summary["errors"][0]["text"], "Netflix")
        self.assertEqual(summary["by_category"]["expense::飲食"]["correct"], 1)

    def test_parse_transaction_text_splits_multiple_amount_items(self):
        import main

        items = main.parse_transaction_text("早餐吃100 搭高鐵1200 跟朋友聚會花1000")

        self.assertEqual(len(items), 3)
        self.assertEqual(items[0], {"text": "早餐吃", "amount": 100})
        self.assertEqual(items[1], {"text": "搭高鐵", "amount": 1200})
        self.assertEqual(items[2], {"text": "跟朋友聚會花", "amount": 1000})

    def test_parse_endpoint_classifies_each_parsed_item(self):
        import main

        result = main.parse(main.ParseRequest(text="早餐吃100 搭高鐵1200"))

        self.assertEqual(result["text"], "早餐吃100 搭高鐵1200")
        self.assertEqual(len(result["items"]), 2)
        self.assertEqual(result["items"][0]["amount"], 100)
        self.assertEqual(result["items"][0]["category"], "飲食")
        self.assertEqual(result["items"][1]["amount"], 1200)
        self.assertEqual(result["items"][1]["category"], "交通")
        self.assertIn("needs_review", result["items"][0])

    def test_parse_endpoint_returns_accounting_app_contract_fields(self):
        import main

        result = main.parse(main.ParseRequest(text="早餐吃100 搭高鐵1200 沒有金額"))

        self.assertEqual(result["unparsedItems"], ["沒有金額"])
        self.assertEqual(result["items"][0]["sourceText"], "早餐吃100")
        self.assertEqual(result["items"][0]["itemText"], "早餐吃")
        self.assertEqual(result["items"][0]["amount"], 100)
        self.assertEqual(result["items"][0]["modelType"], "EXPENSE")
        self.assertEqual(result["items"][0]["modelCategory"], "飲食")
        self.assertEqual(result["items"][0]["modelLabel"], "expense::飲食")
        self.assertIn("confidence", result["items"][0])
        self.assertIn("needsReview", result["items"][0])

    def test_parse_endpoint_preserves_chinese_text(self):
        import main

        result = main.parse(main.ParseRequest(text="今天吃飯100 搭公車20"))

        self.assertEqual(result["text"], "今天吃飯100 搭公車20")
        self.assertEqual(result["items"][0]["sourceText"], "今天吃飯100")
        self.assertEqual(result["items"][0]["itemText"], "今天吃飯")
        self.assertEqual(result["items"][0]["category"], "飲食")
        self.assertEqual(result["items"][1]["sourceText"], "搭公車20")
        self.assertEqual(result["items"][1]["itemText"], "搭公車")
        self.assertEqual(result["items"][1]["category"], "交通")


if __name__ == "__main__":
    unittest.main()
