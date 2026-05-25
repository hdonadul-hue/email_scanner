import csv
import math
import random
import re
from pathlib import Path
from collections import Counter, defaultdict


def tokenize(text):
    return re.findall(r"[a-z0-9']+", text.lower())


def load_dataset(path):
    rows = []

    with open(path, newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)

        for row in reader:
            text = (row.get("text") or "").strip()
            label = (row.get("label") or "").strip().lower()

            if text and label:
                rows.append((text, label))

    return rows


def stratified_split(rows, test_ratio=0.3, seed=42):
    grouped = defaultdict(list)

    for text, label in rows:
        grouped[label].append((text, label))

    rng = random.Random(seed)
    train_rows = []
    test_rows = []

    for label_rows in grouped.values():
        rng.shuffle(label_rows)
        test_size = max(1, round(len(label_rows) * test_ratio))
        test_rows.extend(label_rows[:test_size])
        train_rows.extend(label_rows[test_size:])

    rng.shuffle(train_rows)
    rng.shuffle(test_rows)

    return train_rows, test_rows


def train_naive_bayes(rows):
    class_counts = Counter()
    word_counts = defaultdict(Counter)
    total_words = Counter()
    vocabulary = set()

    for text, label in rows:
        class_counts[label] += 1
        tokens = tokenize(text)

        for token in tokens:
            vocabulary.add(token)
            word_counts[label][token] += 1
            total_words[label] += 1

    model = {
        "class_counts": class_counts,
        "word_counts": word_counts,
        "total_words": total_words,
        "vocabulary": vocabulary,
        "total_rows": len(rows),
    }

    return model


def predict(model, text):
    tokens = tokenize(text)
    vocabulary_size = max(len(model["vocabulary"]), 1)
    scores = {}

    for label, class_count in model["class_counts"].items():
        score = math.log(class_count / model["total_rows"])
        total_words = model["total_words"][label]

        for token in tokens:
            token_count = model["word_counts"][label][token]
            score += math.log((token_count + 1) / (total_words + vocabulary_size))

        scores[label] = score

    return max(scores, key=scores.get)


def evaluate(model, rows):
    labels = sorted(model["class_counts"].keys())
    y_true = []
    y_pred = []

    for text, label in rows:
        y_true.append(label)
        y_pred.append(predict(model, text))

    correct = sum(1 for actual, predicted in zip(y_true, y_pred) if actual == predicted)
    accuracy = correct / len(rows) if rows else 0.0

    confusion = {actual: {predicted: 0 for predicted in labels} for actual in labels}

    for actual, predicted in zip(y_true, y_pred):
        confusion[actual][predicted] += 1

    metrics = {}

    for label in labels:
        true_positive = confusion[label][label]
        false_positive = sum(confusion[other][label] for other in labels if other != label)
        false_negative = sum(confusion[label][other] for other in labels if other != label)

        precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
        recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )

        metrics[label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": sum(confusion[label].values()),
        }

    return accuracy, confusion, metrics


script_dir = Path(__file__).resolve().parent
data = load_dataset(script_dir / "emails.csv")

if len(data) < 2:
    raise ValueError("emails.csv must contain at least two labeled rows.")

train_rows, test_rows = stratified_split(data)
model = train_naive_bayes(train_rows)
accuracy, confusion, metrics = evaluate(model, test_rows)

print("\n" + "=" * 50)
print("PHISHING EMAIL DETECTION MODEL")
print("=" * 50)

print(f"\nAccuracy: {accuracy * 100:.2f}%")

print("\nConfusion Matrix:")
labels = sorted(model["class_counts"].keys())
header = "          " + "  ".join(f"{label:>9}" for label in labels)
print(header)
for actual in labels:
    row = "  ".join(f"{confusion[actual][predicted]:>9}" for predicted in labels)
    print(f"{actual:>9}  {row}")

print("\nClassification Report:")
print(f"{'label':>12} {'precision':>10} {'recall':>10} {'f1-score':>10} {'support':>10}")
for label in labels:
    result = metrics[label]
    print(
        f"{label:>12} "
        f"{result['precision'] * 100:>9.2f}% "
        f"{result['recall'] * 100:>9.2f}% "
        f"{result['f1'] * 100:>9.2f}% "
        f"{result['support']:>10}"
    )

print("\n" + "=" * 50)

custom_email = input("Enter an email message: ")
prediction = predict(model, custom_email)

print("\nPrediction:", prediction.upper())

if prediction == "phishing":
    print("[WARNING] This email may be a phishing attempt.")
else:
    print("[SAFE] This email appears legitimate.")