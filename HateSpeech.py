# HateSpeech.py 
# ==========================================================
#  Detection of Abusive and Hate Speech Dashboard
#  Multilingual BERT (mBERT) fine-tuning & inference GUI
#  Developed by RAJ SHARMA
# ==========================================================

import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import pandas as pd
import numpy as np
import threading
import datetime
import os
import pyttsx3
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import seaborn as sns

# NLP / ML imports
import transformers
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding,
)
from packaging import version
import torch
from datasets import Dataset

import evaluate
from sklearn.metrics import classification_report, accuracy_score, f1_score, precision_score, recall_score

sns.set_style("whitegrid")

# Default pretrained model name for mBERT
DEFAULT_MODEL_NAME = "bert-base-multilingual-cased"

# Basic text preprocessing for Telugu / code-mixed text
import re
def preprocess_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    # remove URLs
    text = re.sub(r"http\S+|www\.\S+", "", text)
    # remove emojis (simple)
    text = re.sub(r"[\U00010000-\U0010ffff]", "", text)
    # remove stray punctuation except Telugu chars (U+0C00–U+0C7F) and ASCII letters/numbers
    text = re.sub(r"[^\w\s\u0C00-\u0C7F']", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    # lowercase ASCII parts (Telugu unaffected)
    text = re.sub(r"[A-Z]+", lambda m: m.group(0).lower(), text)
    return text

class HateSpeechDashboard:
    def __init__(self, root):
        self.root = root
        self.root.title("🛡️ Telugu Hate/Abuse Detection (mBERT)")
        self.root.geometry("1400x850")
        self.root.configure(bg="#111218")

        # ML artifacts
        self.model = None
        self.tokenizer = None
        self.data_collator = None

        # dataset & history
        self.current_dataset = None
        self.results_df = None
        self.history = []

        # TTS
        self.tts_engine = pyttsx3.init()

        # UI setup
        self.setup_ui()

    # ===============================
    #        UI Setup Methods
    # ===============================
    def setup_ui(self):
        main = tk.Frame(self.root, bg="#111218")
        main.pack(fill="both", expand=True, padx=10, pady=10)

        self.create_header(main)

        body = tk.Frame(main, bg="#0f1720")
        body.pack(fill="both", expand=True)

        self.create_left_panel(body)
        self.create_center_panel(body)
        self.create_right_panel(body)

    def create_header(self, parent):
        header = tk.Frame(parent, bg="#0b1220", height=70)
        header.pack(fill="x", pady=(0, 10))
        header.pack_propagate(False)

        title = tk.Label(header, text="🛡️ DETECTION OF ABUSIVE & HATE SPEECH — Telugu (mBERT)",
                         font=("Helvetica", 18, "bold"), bg="#0b1220", fg="#7ef3b7")
        title.pack(pady=18)

    def create_left_panel(self, parent):
        left = tk.Frame(parent, bg="#0b1220", width=340)
        left.pack(side="left", fill="y", padx=(0, 10))
        left.pack_propagate(False)

        tk.Label(left, text="📁 Dataset & Model", font=("Helvetica", 12, "bold"),
                 bg="#0b1220", fg="#7ef3b7").pack(pady=10)

        btn_style = {"font": ("Helvetica", 10, "bold"), "bg": "#1b2530", "fg": "white",
                     "bd": 0, "padx": 8, "pady": 8, "cursor": "hand2"}

        buttons = [
            ("📂 Load Dataset (CSV)", self.load_dataset),
            ("🔁 Preprocess Dataset", self.preprocess_dataset),
            ("📥 Load Model (HF dir)", self.load_model_dir),
            ("🧠 Train / Fine-tune mBERT", self.train_model_dialog),
            ("💾 Save Model", self.save_model_dir),
            ("📤 Export Predictions CSV", self.export_predictions_csv),
        ]

        for text, cmd in buttons:
            tk.Button(left, text=text, command=cmd, **btn_style).pack(fill="x", padx=12, pady=4)

        tk.Label(left, text="🔎 Single Comment Predict", font=("Helvetica", 12, "bold"),
                 bg="#0b1220", fg="#7ef3b7").pack(pady=(20, 8))

        self.single_text = tk.Text(left, height=6, bg="#151c24", fg="white", wrap="word")
        self.single_text.pack(fill="x", padx=12, pady=(0, 6))

        tk.Button(left, text="▶️ Predict Single Comment", command=self.predict_single, bg="#2a7f5d",
                  fg="white", font=("Helvetica", 10, "bold"), bd=0, padx=8, pady=8,
                  cursor="hand2").pack(fill="x", padx=12, pady=4)

        tk.Label(left, text="⚙️ Options", font=("Helvetica", 11, "bold"),
                 bg="#0b1220", fg="#7ef3b7").pack(pady=(18, 6))
        self.model_name_var = tk.StringVar(value=DEFAULT_MODEL_NAME)
        tk.Entry(left, textvariable=self.model_name_var, bg="#151c24", fg="white").pack(fill="x", padx=12, pady=4)
        tk.Label(left, text="Model name (HF)", font=("Helvetica", 8),
                 bg="#0b1220", fg="#9adfbf").pack()

        self.status_label = tk.Label(left, text="STATUS: Idle", bg="#0b1220", fg="#9adfbf", font=("Helvetica", 10))
        self.status_label.pack(pady=12)

    def create_center_panel(self, parent):
        center = tk.Frame(parent, bg="#0f1720")
        center.pack(side="left", fill="both", expand=True, padx=(0, 10))

        notebook = ttk.Notebook(center)
        notebook.pack(fill="both", expand=True)

        style = ttk.Style()
        style.theme_use('default')
        style.configure('TNotebook', background="#0f1720", borderwidth=0)
        style.configure('TNotebook.Tab', background="#0b1220", foreground="white", padding=[10, 8])

        self.tab_dashboard = tk.Frame(notebook, bg="#0b1220")
        self.tab_data = tk.Frame(notebook, bg="#0b1220")
        self.tab_metrics = tk.Frame(notebook, bg="#0b1220")

        notebook.add(self.tab_dashboard, text="📊 Dashboard")
        notebook.add(self.tab_data, text="🗂 Dataset")
        notebook.add(self.tab_metrics, text="📈 Metrics")

        self.fig_dist, self.ax_dist = plt.subplots(figsize=(7, 4))
        self.canvas_dist = FigureCanvasTkAgg(self.fig_dist, master=self.tab_dashboard)
        self.canvas_dist.get_tk_widget().pack(fill="both", expand=True, padx=8, pady=8)

        self.data_preview = tk.Text(self.tab_data, bg="#0f1720", fg="white", height=20)
        self.data_preview.pack(fill="both", expand=True, padx=8, pady=8)

        self.metrics_text = tk.Text(self.tab_metrics, bg="#0f1720", fg="white")
        self.metrics_text.pack(fill="both", expand=True, padx=8, pady=8)

    def create_right_panel(self, parent):
        right = tk.Frame(parent, bg="#0b1220", width=320)
        right.pack(side="right", fill="y")
        right.pack_propagate(False)

        tk.Label(right, text="🔬 Quick Actions", font=("Helvetica", 12, "bold"),
                 bg="#0b1220", fg="#7ef3b7").pack(pady=8)

        tk.Button(right, text="📥 Load Predictions CSV", command=self.load_predictions_csv,
                  bg="#1b2530", fg="white", bd=0, padx=8, pady=8,
                  cursor="hand2").pack(fill="x", padx=12, pady=4)

        tk.Button(right, text="🗑 Clear History", command=self.clear_history,
                  bg="#3f2b2b", fg="white", bd=0, padx=8, pady=8,
                  cursor="hand2").pack(fill="x", padx=12, pady=4)

        tk.Label(right, text="📌 Recent Predictions", font=("Helvetica", 11, "bold"),
                 bg="#0b1220", fg="#7ef3b7").pack(pady=(18, 6))

        self.recent_list = tk.Listbox(right, bg="#151c24", fg="white", height=15)
        self.recent_list.pack(fill="both", expand=False, padx=12, pady=(0, 8))

        tk.Button(right, text="🔊 Speak Last", command=self.speak_last, bg="#2a7f5d",
                  fg="white", bd=0, padx=8, pady=8,
                  cursor="hand2").pack(fill="x", padx=12, pady=4)

    # ===============================
    #  Dataset & Model Management
    # ===============================
    def load_dataset(self):
        path = filedialog.askopenfilename(title="Select dataset CSV", filetypes=[("CSV", "*.csv"), ("All", "*.*")])
        if not path:
            return
        try:
            df = pd.read_csv(path, encoding="utf-8")
            self.current_dataset = df.copy()
            self.status(f"Dataset loaded: {len(df)} rows")
            self.show_dataset_preview(df)
            self.update_distribution_plot(df)
            self.speak(f"Dataset loaded with {len(df)} rows")
        except Exception as e:
            messagebox.showerror("Load error", f"Failed to load dataset: {e}")

    def preprocess_dataset(self):
        if self.current_dataset is None:
            messagebox.showwarning("No dataset", "Please load a dataset first.")
            return
        col = None
        for c in ["Cleaned_Comment", "Original_Comment", "Translated_Comment", "text", "comment"]:
            if c in self.current_dataset.columns:
                col = c
                break
        if col is None:
            messagebox.showerror("Missing column", "No suitable text column found in dataset.")
            return
        self.status("Preprocessing dataset...")
        self.current_dataset["preprocessed_text"] = self.current_dataset[col].fillna("").astype(str).apply(preprocess_text)
        self.status("Preprocessing done ✅")
        self.speak("Dataset preprocessing completed")
        self.show_dataset_preview(self.current_dataset)
        self.update_distribution_plot(self.current_dataset)

    def load_model_dir(self):
        dirpath = filedialog.askdirectory(title="Select HuggingFace model directory (or leave blank to download)")
        if not dirpath:
            model_name = self.model_name_var.get().strip() or DEFAULT_MODEL_NAME
            self.status(f"Loading model: {model_name}")
            try:
                self.tokenizer = AutoTokenizer.from_pretrained(model_name)
                self.model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)
                self.data_collator = DataCollatorWithPadding(self.tokenizer)
                # set a default label map
                self.model.config.id2label = {0: "Non-hate", 1: "Hate"}
                self.model.config.label2id = {"Non-hate": 0, "Hate": 1}
                self.status("✅ Model loaded from Hugging Face Hub.")
                self.speak("Model loaded successfully.")
            except Exception as e:
                messagebox.showerror("Model load error", f"Failed to load model: {e}")
            return

        try:
            self.tokenizer = AutoTokenizer.from_pretrained(dirpath)
            self.model = AutoModelForSequenceClassification.from_pretrained(dirpath)
            self.data_collator = DataCollatorWithPadding(self.tokenizer)
            self.status("✅ Model loaded from local directory.")
            self.speak("Model loaded from directory.")
        except Exception as e:
            messagebox.showerror("Model load error", f"Failed to load local model: {e}")

    def save_model_dir(self):
        if self.model is None or self.tokenizer is None:
            messagebox.showwarning("No model", "No model or tokenizer to save.")
            return
        outdir = filedialog.askdirectory(title="Select directory to save model")
        if not outdir:
            return
        try:
            self.model.save_pretrained(outdir)
            self.tokenizer.save_pretrained(outdir)
            self.status(f"✅ Model saved to {outdir}")
            self.speak("Model saved successfully.")
        except Exception as e:
            messagebox.showerror("Save error", f"Failed to save model: {e}")

    def show_dataset_preview(self, df):
        self.data_preview.delete("1.0", tk.END)
        self.data_preview.insert(tk.END, df.head(10).to_string(index=False))

    def update_distribution_plot(self, df):
        try:
            if "Label" in df.columns:
                self.ax_dist.clear()
                sns.countplot(x="Label", data=df, ax=self.ax_dist)
                self.ax_dist.set_title("Label Distribution")
                self.canvas_dist.draw()
        except Exception:
            pass

    # ===============================
    #  Machine Learning Functions
    # ===============================
    def train_model_dialog(self):
        if self.current_dataset is None or "preprocessed_text" not in self.current_dataset.columns:
            messagebox.showwarning("Prepare dataset", "Load and preprocess dataset first (press 'Preprocess Dataset').")
            return

        dialog = tk.Toplevel(self.root)
        dialog.title("🧠 Train mBERT")
        dialog.geometry("480x420")
        dialog.configure(bg="#0b1220")
        dialog.grab_set()

        tk.Label(dialog, text="Training configuration", font=("Helvetica", 14, "bold"),
                 bg="#0b1220", fg="#7ef3b7").pack(pady=10)

        frame = tk.Frame(dialog, bg="#0b1220")
        frame.pack(pady=8)

        tk.Label(frame, text="Model name / path:", bg="#0b1220", fg="white").grid(row=0, column=0, sticky="w", pady=6)
        model_var = tk.StringVar(value=self.model_name_var.get())
        tk.Entry(frame, textvariable=model_var, width=40).grid(row=0, column=1, pady=6)

        tk.Label(frame, text="Epochs:", bg="#0b1220", fg="white").grid(row=1, column=0, sticky="w", pady=6)
        epochs_var = tk.StringVar(value="2")
        tk.Entry(frame, textvariable=epochs_var, width=10).grid(row=1, column=1, sticky="w", pady=6)

        tk.Label(frame, text="Batch size:", bg="#0b1220", fg="white").grid(row=2, column=0, sticky="w", pady=6)
        batch_var = tk.StringVar(value="16")
        tk.Entry(frame, textvariable=batch_var, width=10).grid(row=2, column=1, sticky="w", pady=6)

        tk.Label(frame, text="Learning rate:", bg="#0b1220", fg="white").grid(row=3, column=0, sticky="w", pady=6)
        lr_var = tk.StringVar(value="2e-5")
        tk.Entry(frame, textvariable=lr_var, width=10).grid(row=3, column=1, sticky="w", pady=6)

        def start_training():
            try:
                model_name = model_var.get().strip() or DEFAULT_MODEL_NAME
                epochs = int(epochs_var.get())
                batch_size = int(batch_var.get())
                lr = float(lr_var.get())

                dialog.destroy()
                self.status("Starting training...")
                self.speak("Starting training. This may take long depending on your hardware.")
                threading.Thread(target=self.train_model, args=(model_name, epochs, batch_size, lr), daemon=True).start()
            except Exception as e:
                messagebox.showerror("Invalid input", f"Invalid training parameters: {e}")

        tk.Button(dialog, text="🚀 Start Training", command=start_training, bg="#2a7f5d",
                  fg="white", font=("Helvetica", 11, "bold"), bd=0, padx=12, pady=8).pack(pady=12)

    def train_model(self, model_name, epochs, batch_size, learning_rate):
        try:
            # print transformer version (debug)
            tver = transformers.__version__
            print("Transformers version detected:", tver)

            self.status("Loading tokenizer & base model...")
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)

            # set stable label mapping
            model.config.id2label = {0: "Non-hate", 1: "Hate"}
            model.config.label2id = {"Non-hate": 0, "Hate": 1}
            self.model = model
            self.data_collator = DataCollatorWithPadding(self.tokenizer)

            # Prepare dataset (IMPORTANT: rename Label -> labels)
            df = self.current_dataset[["preprocessed_text", "Label"]].dropna().reset_index(drop=True)
            df = df.rename(columns={"preprocessed_text": "text", "Label": "labels"})
            df["labels"] = df["labels"].astype(int)

            ds = Dataset.from_pandas(df)

            # split
            ds = ds.train_test_split(test_size=0.15, seed=42)
            train_ds, eval_ds = ds["train"], ds["test"]

            # tokenization (remove original text column to keep only input tensors + labels)
            def tokenize_fn(batch):
                return self.tokenizer(batch["text"], truncation=True, max_length=256)
            train_ds = train_ds.map(tokenize_fn, batched=True, remove_columns=["text"])
            eval_ds = eval_ds.map(tokenize_fn, batched=True, remove_columns=["text"])

            # ensure torch format
            train_ds.set_format(type="torch")
            eval_ds.set_format(type="torch")

            device = "cuda" if torch.cuda.is_available() else "cpu"
            self.status(f"Training on {device} — epochs={epochs}, batch_size={batch_size}")

            # Safe TrainingArguments (compatibility fallback)
            try:
                training_args = TrainingArguments(
                    output_dir="hate_model_out",
                    num_train_epochs=epochs,
                    per_device_train_batch_size=batch_size,
                    per_device_eval_batch_size=batch_size,
                    evaluation_strategy="epoch",
                    save_strategy="epoch",
                    learning_rate=learning_rate,
                    logging_steps=50,
                    load_best_model_at_end=True,
                    metric_for_best_model="f1",
                    save_total_limit=2,
                    push_to_hub=False,
                )
            except TypeError:
                print("⚠️ Legacy TrainingArguments fallback (older transformers).")
                training_args = TrainingArguments(
                    output_dir="hate_model_out",
                    num_train_epochs=epochs,
                    per_device_train_batch_size=batch_size,
                    per_device_eval_batch_size=batch_size,
                    learning_rate=learning_rate,
                    logging_steps=50,
                )

            # metrics
            def compute_metrics(eval_pred):
                logits, labels = eval_pred
                preds = np.argmax(logits, axis=-1)
                return {
                    "accuracy": accuracy_score(labels, preds),
                    "precision": precision_score(labels, preds, zero_division=0),
                    "recall": recall_score(labels, preds, zero_division=0),
                    "f1": f1_score(labels, preds, zero_division=0),
                }

            trainer = Trainer(
                model=model,
                args=training_args,
                train_dataset=train_ds,
                eval_dataset=eval_ds,
                tokenizer=self.tokenizer,
                data_collator=self.data_collator,
                compute_metrics=compute_metrics,
            )

            self.status("🧠 Training started...")
            trainer.train()

            # save fine-tuned model + tokenizer
            trainer.save_model("hate_model_out")
            self.tokenizer.save_pretrained("hate_model_out")

            self.model = trainer.model
            eval_res = trainer.evaluate()
            result_text = ", ".join([f"{k}: {v:.3f}" for k, v in eval_res.items() if isinstance(v, (float, int))])
            self.status("✅ Training complete — " + result_text)

            preds = trainer.predict(eval_ds)
            y_true, y_pred = preds.label_ids, np.argmax(preds.predictions, axis=-1)
            report = classification_report(y_true, y_pred, digits=4, zero_division=0)
            self.metrics_text.delete("1.0", tk.END)
            self.metrics_text.insert(tk.END, "Evaluation report:\n" + report)
            self.speak("Training complete")

        except Exception as e:
            messagebox.showerror("Training error", f"Training failed: {e}")
            self.status("Training failed")

    def predict_single(self):
        text = self.single_text.get("1.0", tk.END).strip()
        if not text:
            messagebox.showwarning("Empty text", "Enter a comment to predict.")
            return
        if self.model is None or self.tokenizer is None:
            messagebox.showwarning("No model", "Load or train a model first.")
            return
        try:
            self.status("Tokenizing and predicting...")
            pre = preprocess_text(text)
            inputs = self.tokenizer(pre, truncation=True, max_length=256, return_tensors="pt")
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.model.to(device)
            inputs = {k: v.to(device) for k, v in inputs.items()}
            with torch.no_grad():
                out = self.model(**inputs)
                logits = out.logits
                probs = torch.softmax(logits, dim=-1).cpu().numpy()[0]
                pred = int(torch.argmax(logits, axis=-1).cpu().numpy()[0])

            # use id2label if defined
            if hasattr(self.model.config, "id2label") and isinstance(self.model.config.id2label, dict):
                label_map = {int(k): v for k, v in self.model.config.id2label.items()}
            else:
                label_map = {0: "Non-hate / Normal", 1: "Hate / Abusive"}

            result_text = f"Prediction: {label_map.get(pred, 'Unknown')} (score: {probs[pred]:.3f})"
            ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            self.history.insert(0, (ts, text, pred, float(probs[pred])))
            self.recent_list.insert(0, f"[{ts}] {label_map.get(pred, 'Unknown')} — {text[:60]}...")
            self.status(result_text)
            messagebox.showinfo("Prediction", result_text)
            self.speak(result_text)
        except Exception as e:
            messagebox.showerror("Prediction error", f"Failed to predict: {e}")

    def load_predictions_csv(self):
        path = filedialog.askopenfilename(
            title="Load predictions CSV",
            filetypes=[("CSV", "*.csv"), ("All", "*.*")],
        )
        if not path:
            return

        # Try common encodings if UTF-8 fails
        encodings_to_try = ["utf-8", "utf-8-sig", "latin1", "cp1252"]
        df = None
        last_exc = None
        for enc in encodings_to_try:
            try:
                df = pd.read_csv(path, encoding=enc)
                # success
                break
            except Exception as e:
                last_exc = e
                # keep trying other encodings

        if df is None:
            messagebox.showerror("Load error", f"Failed to load CSV. Last error: {last_exc}")
            self.status("Failed to load predictions CSV")
            return

        # Basic validation & helpful user feedback
        if df.empty:
            messagebox.showwarning("Empty file", "The selected CSV is empty.")
            self.status("Loaded CSV is empty")
            return

        # Save and show preview
        try:
            self.results_df = df
            self.status(f"Predictions loaded: {len(df)} rows")
            self.show_results_preview()

            # If there's a column named 'Predicted_Label' or similar, try to show top counts
            if "Predicted_Label" in df.columns or "Label" in df.columns:
                col = "Predicted_Label" if "Predicted_Label" in df.columns else "Label"
                try:
                    self.ax_dist.clear()
                    sns.countplot(x=col, data=df, ax=self.ax_dist)
                    self.ax_dist.set_title("Loaded predictions label distribution")
                    self.canvas_dist.draw()
                except Exception:
                    pass

            self.speak(f"Predictions loaded. {len(df)} rows.")
        except Exception as e:
            messagebox.showerror("Load error", f"Failed to process loaded CSV: {e}")
            self.status("Error processing predictions CSV")


    def show_results_preview(self):
        if self.results_df is None:
            return
        preview = self.results_df.head(20).to_string(index=False)
        self.data_preview.delete("1.0", tk.END)
        self.data_preview.insert(tk.END, preview)

    def export_predictions_csv(self):
        if not self.history and self.results_df is None:
            messagebox.showwarning("No results", "No predictions to export.")
            return
        out = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV","*.csv")])
        if not out:
            return
        try:
            hist_df = pd.DataFrame(self.history, columns=["Timestamp","Text","Predicted_Label","Score"])
            if self.results_df is not None and hist_df.shape[0] == 0:
                combined = self.results_df
            elif self.results_df is not None:
                combined = pd.concat([self.results_df, hist_df], ignore_index=True, sort=False)
            else:
                combined = hist_df
            combined.to_csv(out, index=False, encoding="utf-8-sig")
            self.status(f"Exported predictions to {out}")
            self.speak("Predictions exported")
        except Exception as e:
            messagebox.showerror("Export error", f"Failed to export: {e}")

    def clear_history(self):
        self.history = []
        self.recent_list.delete(0, tk.END)
        self.status("History cleared")

    def speak(self, text: str):
        def _speak():
            try:
                engine = pyttsx3.init()
                engine.setProperty('rate', 170)
                engine.setProperty('volume', 1.0)
                engine.say(text)
                engine.runAndWait()
                engine.stop()
            except RuntimeError:
                pass
            except Exception as e:
                print("TTS error:", e)
        threading.Thread(target=_speak, daemon=True).start()

    def speak_last(self):
        if not self.history:
            self.speak("No recent predictions")
            return
        last = self.history[0]
        label_name = "Hate or Abusive" if last[2] == 1 else "Non hate or normal"
        text = f"Last prediction: {label_name} with score {last[3]:.2f}"
        self.speak(text)

    def status(self, text: str):
        self.status_label.config(text=f"STATUS: {text}")

# ---------------------------
# Run the app
# ---------------------------
if __name__ == "__main__":
    root = tk.Tk()
    app = HateSpeechDashboard(root)
    root.mainloop()
