"""
Quick Start Script for Telugu Hate Speech Detection using mBERT
Automatically checks dependencies, generates synthetic dataset, and trains base model.
"""

import os, sys, subprocess

print("="*70)
print("  TELUGU HATE SPEECH DETECTION - QUICK START (mBERT)")
print("="*70)

print("\n📦 Checking dependencies...")
try:
    import transformers
    import datasets
    import torch
    import pandas
    import sklearn
    import joblib
    print("✅ All dependencies available!")
except ImportError as e:
    print(f"❌ Missing dependency: {e}")
    print("\n💡 Installing required packages...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", 
        "transformers", "datasets", "torch", "scikit-learn", "pandas", "joblib"])
    print("✅ Packages installed successfully!")

# === Generate Synthetic Dataset if not exists ===
DATA_PATH = r"C:\Users\rajsh\OneDrive\Desktop\TeluguHateDetection\dataset\telugu_hate_speech.csv"
os.makedirs(os.path.dirname(DATA_PATH), exist_ok=True)

if not os.path.exists(DATA_PATH):
    print("\n🧩 Generating synthetic Telugu dataset...")
    import pandas as pd
    import random
    random.seed(42)
    comments = []
    for i in range(500):
        txt = random.choice([
            "చాలా బాగుంది!", "ఇది నిజంగా సహాయకారం", "ఈ వ్యక్తి పనికిరాదు", "నీకు తెలివి లేదు",
            "అద్భుతంగా ఉంది", "బాగోలేదు", "అవమానకర వ్యాఖ్య", "సూపర్ వీడియో!", "చెత్త వ్యాఖ్య"
        ])
        label = 1 if "పనికిరాదు" in txt or "అవమానకర" in txt or "చెత్త" in txt or "తెలివి లేదు" in txt else 0
        comments.append([i, txt, label])
    df = pd.DataFrame(comments, columns=["Comment_ID","Cleaned_Comment","Label"])
    df.to_csv(DATA_PATH, index=False, encoding="utf-8-sig")
    print(f"✅ Sample dataset created at {DATA_PATH}")
else:
    print(f"✅ Using existing dataset: {DATA_PATH}")

print("\n🧠 Training quick-start model (mBERT)...")
with open("Train_HateSpeech_mBERT.py", "r", encoding="utf-8") as f:
    code = f.read()
exec(code)


print("\n🚀 Quick start setup complete!")
print("="*70)
