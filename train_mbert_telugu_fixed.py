import re, torch, numpy as np, pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split
from datasets import Dataset
from torch.nn import CrossEntropyLoss
from transformers import (
    AutoTokenizer, AutoModelForSequenceClassification,
    DataCollatorWithPadding, TrainingArguments, Trainer
)

# === Paths ===
DATA_PATH = r"C:\Users\rajsh\OneDrive\Desktop\TeluguHateDetection\dataset\telugu_hate_dataset_5000.csv"
MODEL_SAVE_DIR = r"C:\Users\rajsh\OneDrive\Desktop\TeluguHateDetection\models\mbert_telugu_hate_fixed"
MODEL_NAME = "bert-base-multilingual-cased"

# === Preprocess function ===
def preprocess_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"[^0-9A-Za-z\u0C00-\u0C7F ]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

# === Load dataset ===
df = pd.read_csv(DATA_PATH)
text_col = "Cleaned_Comment" if "Cleaned_Comment" in df.columns else "Original_Comment"
df = df.dropna(subset=[text_col, "Label"]).reset_index(drop=True)
df["text"] = df[text_col].astype(str).apply(preprocess_text)
df["labels"] = df["Label"].astype(int)

# === Train/test split ===
train_df, test_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df["labels"])
train_ds = Dataset.from_pandas(train_df[["text", "labels"]])
test_ds = Dataset.from_pandas(test_df[["text", "labels"]])

# === Tokenizer & model ===
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

def tokenize_fn(batch):
    return tokenizer(batch["text"], truncation=True, max_length=256)

train_ds = train_ds.map(tokenize_fn, batched=True)
test_ds = test_ds.map(tokenize_fn, batched=True)

model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)
model.config.id2label = {0: "Non-Hate", 1: "Hate"}
model.config.label2id = {"Non-Hate": 0, "Hate": 1}

# === Custom Trainer with weighted loss ===
class WeightedTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.get("logits")
        weights = torch.tensor([1.0, 1.8]).to(logits.device)  # 1.8x weight for minority class
        loss_fct = CrossEntropyLoss(weight=weights)
        loss = loss_fct(logits.view(-1, model.config.num_labels), labels.view(-1))
        return (loss, outputs) if return_outputs else loss

# === Metrics ===
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "precision": precision_score(labels, preds, zero_division=0),
        "recall": recall_score(labels, preds, zero_division=0),
        "f1": f1_score(labels, preds, zero_division=0),
    }

# === Training Args ===
args = TrainingArguments(
    output_dir=MODEL_SAVE_DIR,
    eval_strategy="epoch",  # use eval_strategy for Transformers ≥4.45
    save_strategy="epoch",
    learning_rate=2e-5,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    num_train_epochs=3,
    weight_decay=0.01,
    logging_steps=50,
    load_best_model_at_end=True,
    metric_for_best_model="f1",
    save_total_limit=2,
)

# === Train ===
trainer = WeightedTrainer(
    model=model,
    args=args,
    train_dataset=train_ds,
    eval_dataset=test_ds,
    tokenizer=tokenizer,
    data_collator=data_collator,
    compute_metrics=compute_metrics,
)

print("🧠 Fine-tuning mBERT on Telugu hate speech dataset...")
trainer.train()

print("\n📊 Evaluation Results:")
results = trainer.evaluate()
print(results)

# === Save fine-tuned model ===
print("\n💾 Saving fine-tuned model...")
trainer.save_model(MODEL_SAVE_DIR)
tokenizer.save_pretrained(MODEL_SAVE_DIR)
print(f"✅ Model saved at: {MODEL_SAVE_DIR}")

# === Test predictions ===
sample_texts = [
    "చాలా బాగుంది!",
    "ఈ వ్యక్తి పనికిరాడు.",
    "నీ వీడియో చాలా అద్భుతంగా ఉంది.",
    "నువ్వు చెడ్డవాడివి."
]

print("\n🔍 Sample Predictions:")
for text in sample_texts:
    inputs = tokenizer(preprocess_text(text), return_tensors="pt", truncation=True, padding=True, max_length=256)
    with torch.no_grad():
        outputs = model(**inputs)
        pred = torch.argmax(outputs.logits, dim=-1).item()
    print(f"{text} → {'HATE' if pred==1 else 'NON-HATE'}")
