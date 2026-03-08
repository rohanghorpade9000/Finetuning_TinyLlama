"""
Evaluate the fine-tuned sentiment analysis model.
Calculates accuracy, precision, recall, F1 score, and confusion matrix.
"""

import torch
from unsloth import FastLanguageModel
from peft import PeftModel
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
import json

# ============================================================
# STEP 1: Test dataset
# ============================================================

# These examples should NOT be in your training data
# They test if the model generalizes to unseen inputs
test_examples = [
    # Positive examples
    {"text": "This is the best coffee I've ever had!", "label": "positive"},
    {"text": "I'm so excited about my new job!", "label": "positive"},
    {"text": "The customer support was incredibly helpful.", "label": "positive"},
    {"text": "What a beautiful sunset today.", "label": "positive"},
    {"text": "I absolutely love this new phone.", "label": "positive"},
    {"text": "The team did an outstanding job.", "label": "positive"},
    {"text": "This restaurant exceeded my expectations.", "label": "positive"},
    {"text": "Feeling grateful for my amazing friends.", "label": "positive"},
    {"text": "The concert was absolutely incredible!", "label": "positive"},
    {"text": "Best decision I ever made.", "label": "positive"},
    {"text": "My vacation was perfect in every way.", "label": "positive"},
    {"text": "This book changed my life.", "label": "positive"},
    {"text": "The food here is delicious!", "label": "positive"},
    {"text": "I passed my exam with flying colors!", "label": "positive"},
    {"text": "Such a wonderful experience overall.", "label": "positive"},
    {"text": "The hotel room was spotless and comfortable.", "label": "positive"},
    {"text": "I'm really impressed with the quality.", "label": "positive"},
    
    # Negative examples
    {"text": "This product broke after one day.", "label": "negative"},
    {"text": "Worst experience of my life.", "label": "negative"},
    {"text": "I'm really disappointed with the service.", "label": "negative"},
    {"text": "The food was cold and tasteless.", "label": "negative"},
    {"text": "Complete waste of money.", "label": "negative"},
    {"text": "I regret buying this.", "label": "negative"},
    {"text": "The movie was boring and too long.", "label": "negative"},
    {"text": "Terrible customer service, never coming back.", "label": "negative"},
    {"text": "This app crashes constantly.", "label": "negative"},
    {"text": "I feel so frustrated with this company.", "label": "negative"},
    {"text": "The quality is much worse than expected.", "label": "negative"},
    {"text": "I waited two hours and nobody helped me.", "label": "negative"},
    {"text": "This is completely unacceptable.", "label": "negative"},
    {"text": "The flight was delayed and they lost my luggage.", "label": "negative"},
    {"text": "I'm never ordering from here again.", "label": "negative"},
    {"text": "Such a frustrating experience.", "label": "negative"},
    {"text": "The instructions were confusing and wrong.", "label": "negative"},
    
    # Neutral examples
    {"text": "The meeting is at 3pm.", "label": "neutral"},
    {"text": "I bought a new laptop yesterday.", "label": "neutral"},
    {"text": "The package weighs about 5 pounds.", "label": "neutral"},
    {"text": "She works at a bank downtown.", "label": "neutral"},
    {"text": "The store opens at 9am.", "label": "neutral"},
    {"text": "I'm reading a book about history.", "label": "neutral"},
    {"text": "The car is parked outside.", "label": "neutral"},
    {"text": "We moved to this city last year.", "label": "neutral"},
    {"text": "The report contains 50 pages.", "label": "neutral"},
    {"text": "My flight leaves tomorrow morning.", "label": "neutral"},
    {"text": "The office is on the third floor.", "label": "neutral"},
    {"text": "I usually wake up at 7am.", "label": "neutral"},
    {"text": "The conference is scheduled for next month.", "label": "neutral"},
    {"text": "She has two dogs and a cat.", "label": "neutral"},
    {"text": "The document was sent via email.", "label": "neutral"},
    {"text": "I attended three meetings today.", "label": "neutral"},
]

# ============================================================
# STEP 2: Load model and adapter
# ============================================================

print("Loading model...")

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="unsloth/tinyllama-bnb-4bit",
    max_seq_length=512,
    load_in_4bit=True,
)

print("Loading fine-tuned adapter...")
model = PeftModel.from_pretrained(model, "sentiment_adapter")

FastLanguageModel.for_inference(model)

print("Model ready!\n")

# ============================================================
# STEP 3: Run predictions
# ============================================================

print("Running predictions on test set...")
print("=" * 50)

predictions = []
actual_labels = []
results_detail = []

for example in test_examples:
    # Format prompt
    prompt = f"<|user|>\nSentiment: {example['text']}\n<|assistant|>\n"
    
    # Tokenize and generate
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    outputs = model.generate(
        **inputs,
        max_new_tokens=10,
        temperature=0.1,
        do_sample=True,
    )
    
    # Decode response
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    answer = response.split("<|assistant|>")[-1].strip()
    answer = answer.split()[0].lower() if answer else "unknown"
    
    # Clean up answer (remove punctuation)
    answer = answer.strip(".,!?:;")
    
    # Store results
    predictions.append(answer)
    actual_labels.append(example["label"])
    
    # Track if correct
    is_correct = answer == example["label"]
    results_detail.append({
        "text": example["text"],
        "actual": example["label"],
        "predicted": answer,
        "correct": is_correct
    })

# ============================================================
# STEP 4: Calculate metrics
# ============================================================

# Define label order for confusion matrix
labels = ["positive", "negative", "neutral"]

# Calculate accuracy
accuracy = accuracy_score(actual_labels, predictions)

# Calculate precision, recall, F1 per class
precision, recall, f1, support = precision_recall_fscore_support(
    actual_labels, 
    predictions, 
    labels=labels,
    average=None,
    zero_division=0
)

# Calculate macro averages
precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
    actual_labels, 
    predictions, 
    labels=labels,
    average="macro",
    zero_division=0
)

# Build confusion matrix
cm = confusion_matrix(actual_labels, predictions, labels=labels)

# ============================================================
# STEP 5: Display results
# ============================================================

print("\n" + "=" * 50)
print("EVALUATION RESULTS")
print("=" * 50)

print(f"\nTest examples: {len(test_examples)}")
print(f"Accuracy: {accuracy:.1%}")
print(f"Macro F1: {f1_macro:.3f}")

print("\n" + "-" * 50)
print("PER-CLASS METRICS")
print("-" * 50)
print(f"{'Class':<12} {'Precision':<12} {'Recall':<12} {'F1':<12} {'Support':<10}")
print("-" * 50)
for i, label in enumerate(labels):
    print(f"{label:<12} {precision[i]:<12.3f} {recall[i]:<12.3f} {f1[i]:<12.3f} {support[i]:<10}")

print("\n" + "-" * 50)
print("CONFUSION MATRIX")
print("-" * 50)
print(f"{'':>12} {'positive':>12} {'negative':>12} {'neutral':>12}  (predicted)")
print("-" * 50)
for i, label in enumerate(labels):
    row = f"{label:<12}"
    for j in range(len(labels)):
        row += f" {cm[i][j]:>12}"
    print(row)
print("(actual)")

# ============================================================
# STEP 6: Show incorrect predictions
# ============================================================

incorrect = [r for r in results_detail if not r["correct"]]

if incorrect:
    print("\n" + "-" * 50)
    print(f"INCORRECT PREDICTIONS ({len(incorrect)} total)")
    print("-" * 50)
    for r in incorrect:
        print(f"Text: \"{r['text'][:60]}...\"" if len(r['text']) > 60 else f"Text: \"{r['text']}\"")
        print(f"  Actual: {r['actual']}, Predicted: {r['predicted']}")
        print()

# ============================================================
# STEP 7: Save results to file
# ============================================================

results_summary = {
    "total_examples": len(test_examples),
    "accuracy": round(accuracy, 4),
    "macro_f1": round(f1_macro, 4),
    "per_class": {
        label: {
            "precision": round(precision[i], 4),
            "recall": round(recall[i], 4),
            "f1": round(f1[i], 4),
            "support": int(support[i])
        }
        for i, label in enumerate(labels)
    },
    "confusion_matrix": {
        "labels": labels,
        "matrix": cm.tolist(),
        "description": "Rows = actual, Columns = predicted"
    },
    "all_predictions": [
        {
            "query": r["text"],
            "expected": r["actual"],
            "model_response": r["predicted"],
            "correct": r["correct"]
        }
        for r in results_detail
    ],
    "incorrect_predictions": [
        {
            "query": r["text"],
            "expected": r["actual"],
            "model_response": r["predicted"]
        }
        for r in incorrect
    ]
}

with open("evaluation_results.json", "w") as f:
    json.dump(results_summary, f, indent=2)

print("\n" + "=" * 50)
print("Results saved to 'evaluation_results.json'")
print("=" * 50)