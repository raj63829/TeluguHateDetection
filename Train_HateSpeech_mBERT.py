# ==========================================================
#  Train_HateSpeech_mBERT.py
#  Hate & Abusive Speech Detection in Telugu Comments
#  using Multilingual BERT (mBERT)
#  Developed by RAJ SHARMA
# ==========================================================

import pandas as pd
import os
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
    DataCollatorWithPadding
)
from datasets import Dataset
import numpy as np
import torch

# === File Paths ===
DATA_PATH = r"C:\Users\rajsh\OneDrive\Desktop\TeluguHateDetection\dataset\telugu_hate_speech.csv"
MODEL_SAVE_DIR = r"C:\Users\rajsh\OneDrive\Desktop\TeluguHateDetection\models\mbert_telugu_hate"
os.makedirs(MODEL_SAVE_DIR, exist_ok=True)

# === Load Dataset ===
print("📥 Loading dataset...")
df = pd.read_csv(DATA_PATH)
print(f"✅ Loaded {len(df)} rows")

# === Preprocess & Prepare ===
if "Cleaned_Comment" in df.columns:
    text_col = "Cleaned_Comment"
elif "Original_Comment" in df.columns:
    text_col = "Original_Comment"
else:
    raise ValueError("No suitable text column found in dataset!")

df = df.dropna(subset=[text_col, "Label"]).reset_index(drop=True)
df["text"] = df[text_col].astype(str)
df["labels"] = df["Label"].astype(int)

# === Split Train/Test ===
train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)
print(f"Training: {len(train_df)} | Testing: {len(test_df)}")

# === HuggingFace Datasets ===
from datasets import Dataset
train_ds = Dataset.from_pandas(train_df[["text", "labels"]])
test_ds = Dataset.from_pandas(test_df[["text", "labels"]])

# === Tokenizer & Model ===
MODEL_NAME = "bert-base-multilingual-cased"
print(f"🔤 Loading tokenizer & model: {MODEL_NAME}")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

def tokenize_fn(batch):
    return tokenizer(batch["text"], truncation=True, padding=False, max_length=256)

train_ds = train_ds.map(tokenize_fn, batched=True)
test_ds = test_ds.map(tokenize_fn, batched=True)

data_collator = DataCollatorWithPadding(tokenizer=tokenizer)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)

# === Training Config ===
# === Safe TrainingArguments ===
from packaging import version
import transformers

tver = transformers.__version__
print(f"Using Transformers version: {tver}")

try:
    # ✅ Try modern syntax (Transformers ≥4.x)
    args = TrainingArguments(
        output_dir=MODEL_SAVE_DIR,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        learning_rate=2e-5,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        num_train_epochs=2,
        weight_decay=0.01,
        logging_steps=50,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        save_total_limit=2,
    )
except TypeError:
    # 🧩 Fallback for older HF versions that don't support new args
    print("⚠️ Detected older Transformers version – using legacy TrainingArguments...")
    args = TrainingArguments(
        output_dir=MODEL_SAVE_DIR,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        num_train_epochs=2,
        learning_rate=2e-5,
        logging_steps=50,
        save_total_limit=2,
    )


# === Metrics ===
from sklearn.metrics import precision_score, recall_score, f1_score

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    acc = accuracy_score(labels, preds)
    f1 = f1_score(labels, preds)
    prec = precision_score(labels, preds)
    rec = recall_score(labels, preds)
    return {"accuracy": acc, "f1": f1, "precision": prec, "recall": rec}

# === Trainer ===
trainer = Trainer(
    model=model,
    args=args,
    train_dataset=train_ds,
    eval_dataset=test_ds,
    tokenizer=tokenizer,
    data_collator=data_collator,
    compute_metrics=compute_metrics,
)

# === Train ===
print("🧠 Fine-tuning mBERT model...")
trainer.train()

# === Evaluate ===
print("\n📊 Evaluating model on test data...")
results = trainer.evaluate()
print(results)

# === Save Model ===
print("\n💾 Saving fine-tuned model...")
model.save_pretrained(MODEL_SAVE_DIR)
tokenizer.save_pretrained(MODEL_SAVE_DIR)

# === Inference Test ===
sample = "ఈ వ్యక్తి పనికిరాడు"
inputs = tokenizer(sample, return_tensors="pt", truncation=True, padding=True)
outputs = model(**inputs)
pred = torch.argmax(outputs.logits, axis=-1).item()
print(f"🔎 Sample prediction: {sample} -> {'HATE' if pred==1 else 'NON-HATE'}")

print("\n✅ Training Complete!")
print(f"Model saved at: {MODEL_SAVE_DIR}")
