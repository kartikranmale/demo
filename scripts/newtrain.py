import re
import os
from typing import List, Optional, Dict
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils import clip_grad_norm_
from transformers import DistilBertTokenizer, DistilBertModel, get_linear_schedule_with_warmup
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, f1_score
import warnings

# Suppress sklearn warnings
warnings.filterwarnings("ignore", category=UserWarning)



# --- CHOOSE YOUR TARGET ---
# Change this to "category" to train the category model
TARGET_COLUMN = "priority"
# TARGET_COLUMN = "category"

DATA_PATH = "edaifinal.csv"
MODEL_SAVE_PATH = f"model_store/email_distilbert_{TARGET_COLUMN}_90.pth" # New save path
TOKENIZER_SAVE_DIR = "tokenizer_saved"


MAX_LEN = 256
BATCH_SIZE = 32      # Increased from 16
EPOCHS = 8           # Increased from 3 (THIS IS THE BIGGEST CHANGE)
FREEZE_EPOCHS = 1    # Keep at 1
LR = 3e-5            # Increased from 2e-5
# --- End of Changes ---

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ============================================================================
# DATASET & MODEL (Unchanged)
# ============================================================================

class EmailDataset(Dataset):
    def __init__(self, texts: List[str], domain_ids: List[int], labels: List[int],
                 tokenizer: DistilBertTokenizer, max_len: int):
        self.texts = texts
        self.domain_ids = domain_ids
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        # Handle potential None or NaN values in text
        text = str(self.texts[idx]) if self.texts[idx] else ""

        enc = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=self.max_len,
            return_tensors="pt"
        )

        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "domain_id": torch.tensor(self.domain_ids[idx], dtype=torch.long),
            "labels": torch.tensor(self.labels[idx], dtype=torch.long)
        }

class HybridDistilBERT(nn.Module):
    def __init__(self, num_domains: int, num_labels: int, domain_emb_dim: int = 32, dropout: float = 0.3):
        super().__init__()
        self.bert = DistilBertModel.from_pretrained("distilbert-base-uncased")
        self.domain_emb = nn.Embedding(num_domains, domain_emb_dim)
        hidden = self.bert.config.hidden_size + domain_emb_dim

        self.classifier = nn.Sequential(
            nn.Linear(hidden, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_labels)
        )

    def forward(self, input_ids, attention_mask, domain_id):
        cls = self.bert(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0, :]
        d_emb = self.domain_emb(domain_id)
        x = torch.cat([cls, d_emb], dim=1)
        return self.classifier(x)

# ============================================================================
# DOMAIN ENCODING (Unchanged)
# ============================================================================

def build_domain_mapping(df: pd.DataFrame, domain_col: str) -> Dict[str, int]:
    """Build dynamic domain mapping"""
    domains = df[domain_col].value_counts()
    frequent_domains = domains[domains >= 2].index.tolist()
    domain2id = {d: i for i, d in enumerate(sorted(frequent_domains))}
    domain2id['unknown'] = len(domain2id)
    return domain2id

# ============================================================================
# MAIN TRAINING FUNCTION (MODIFIED TO SAVE PREDICTIONS)
# ============================================================================

def train_distilbert_model():
    """Train model with pre-labeled data"""

    print("=" * 80)
    print(f"🚀 Training DistilBERT for: {TARGET_COLUMN.upper()} (90% Accuracy Target)")
    print(f"   Hyperparameters: EPOCHS={EPOCHS}, BATCH_SIZE={BATCH_SIZE}, LR={LR}")
    print("=" * 80)

    # Load data
    print(f"\n📂 Loading data from '{DATA_PATH}'...")
    try:
        df = pd.read_csv(DATA_PATH)
    except FileNotFoundError:
        print(f"❌ Error: Data file not found at '{DATA_PATH}'")
        return

    print("✅ Using existing 'preprocessed_text', 'sender_domain', and target columns.")
    df['preprocessed_text'] = df['preprocessed_text'].fillna('')
    df['sender_domain'] = df['sender_domain'].fillna('unknown')

    # Build domain mapping
    print("🌐 Processing sender domains...")
    DOMAIN2ID = build_domain_mapping(df, 'sender_domain')
    df["sender_domain_id"] = df["sender_domain"].map(DOMAIN2ID).fillna(DOMAIN2ID['unknown']).astype(int)

    # Create label mappings
    print(f"🏷️ Processing target labels from '{TARGET_COLUMN}' column...")
    
    # --- NEW: Ensure labels are strings for robustness ---
    df[TARGET_COLUMN] = df[TARGET_COLUMN].astype(str)
    
    labels_sorted = sorted(df[TARGET_COLUMN].dropna().unique())
    label2id = {lbl: i for i, lbl in enumerate(labels_sorted)}
    id2label = {v: k for k, v in label2id.items()}
    df["label_id"] = df[TARGET_COLUMN].map(label2id)

    if df["label_id"].isnull().any():
        print(f"Warning: Found {df['label_id'].isnull().sum()} rows with missing target labels. They will be dropped.")
        df = df.dropna(subset=["label_id"])

    df["label_id"] = df["label_id"].astype(int)

    print(f"\n✅ Total unique labels: {len(labels_sorted)}")
    print(df[TARGET_COLUMN].value_counts())

    # Split data
    print("\n📊 Splitting data...")
    try:
        train_df, val_df = train_test_split(
            df,
            test_size=0.2,
            random_state=42,
            stratify=df["label_id"]
        )
    except ValueError:
        print("   ⚠️ Stratification not possible, using random split")
        train_df, val_df = train_test_split(df, test_size=0.2, random_state=42)

    # Prepare data loaders
    print("🔧 Preparing data loaders...")
    tokenizer = DistilBertTokenizer.from_pretrained("distilbert-base-uncased")

    train_ds = EmailDataset(
        train_df["preprocessed_text"].tolist(),
        train_df["sender_domain_id"].tolist(),
        train_df["label_id"].tolist(),
        tokenizer,
        MAX_LEN
    )

    val_ds = EmailDataset(
        val_df["preprocessed_text"].tolist(),
        val_df["sender_domain_id"].tolist(),
        val_df["label_id"].tolist(),
        tokenizer,
        MAX_LEN
    )

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    # --- IMPORTANT: shuffle=False is critical for saving predictions ---
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

    # Initialize model
    print("🧠 Initializing HybridDistilBERT model...")
    model = HybridDistilBERT(
        num_domains=len(DOMAIN2ID),
        num_labels=len(label2id)
    ).to(DEVICE)

    # Calculate class weights
    class_weights = compute_class_weight(
        "balanced",
        classes=np.array(list(label2id.values())),
        y=train_df["label_id"].values
    )

    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(class_weights, dtype=torch.float).to(DEVICE)
    )
    optimizer = optim.AdamW(model.parameters(), lr=LR)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=0,
        num_training_steps=EPOCHS * len(train_loader)
    )

    # Training loop
    print(f"\n🎯 Starting training for {EPOCHS} epochs...")
    print(f" Wall clock time will be longer than previous run.")
    print(f"   Device: {DEVICE}")
    print(f"   Training samples: {len(train_df)}")
    print(f"   Validation samples: {len(val_df)}")

    def set_bert_requires_grad(m: nn.Module, flag: bool):
        for p in m.bert.parameters():
            p.requires_grad = flag

    best_f1 = -1.0
    
    # --- NEW: Store final epoch predictions here ---
    all_preds = []
    all_true = []

    for epoch in range(1, EPOCHS + 1):
        if epoch <= FREEZE_EPOCHS:
            set_bert_requires_grad(model, False)
            print(f"\n📘 Epoch {epoch}/{EPOCHS} - BERT layers FROZEN")
        else:
            set_bert_requires_grad(model, True)
            print(f"\n📗 Epoch {epoch}/{EPOCHS} - BERT layers UNFROZEN")

        model.train()
        total_loss = 0.0

        # --- Training Step ---
        for batch_idx, batch in enumerate(train_loader):
            input_ids = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            domain_id = batch["domain_id"].to(DEVICE)
            labels = batch["labels"].to(DEVICE)

            optimizer.zero_grad()
            outputs = model(input_ids, attention_mask, domain_id)
            loss = criterion(outputs, labels)
            loss.backward()
            clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            total_loss += loss.item()

            if (batch_idx + 1) % 10 == 0:
                 print(f"   Batch {batch_idx + 1}/{len(train_loader)} - Loss: {loss.item():.4f}")

        avg_loss = total_loss / len(train_loader)

        # --- Validation Step ---
        model.eval()
        
        # --- NEW: Reset lists *for this epoch* ---
        all_preds_epoch = []
        all_true_epoch = []

        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch["input_ids"].to(DEVICE)
                attention_mask = batch["attention_mask"].to(DEVICE)
                domain_id = batch["domain_id"].to(DEVICE)
                labels = batch["labels"].to(DEVICE)

                outputs = model(input_ids, attention_mask, domain_id)
                preds = torch.argmax(outputs, dim=1)

                all_preds_epoch.extend(preds.cpu().tolist())
                all_true_epoch.extend(labels.cpu().tolist())

        f1 = f1_score(all_true_epoch, all_preds_epoch, average='macro')

        print(f"\n   📊 Epoch {epoch} Results:")
        print(f"       Train Loss: {avg_loss:.4f}")
        print(f"       Val Macro F1: {f1:.4f}")

        # --- Save Best Model ---
        if f1 > best_f1:
            best_f1 = f1
            print(f"   💾 New best F1 score! Saving model to {MODEL_SAVE_PATH}")
            os.makedirs(os.path.dirname(MODEL_SAVE_PATH) or ".", exist_ok=True)

            torch.save({
                "model_state": model.state_dict(),
                "label2id": label2id,
                "id2label": id2label,
                "DOMAIN2ID": DOMAIN2ID,
            }, MODEL_SAVE_PATH)

            tokenizer.save_pretrained(TOKENIZER_SAVE_DIR)
        else:
             print(f"   F1 score did not improve from {best_f1:.4f}")

        # --- NEW: Store results of the *last* epoch for saving ---
        if epoch == EPOCHS:
            all_preds = all_preds_epoch
            all_true = all_true_epoch

    print("\n" + "=" * 80)
    print("📈 Final Validation Report (for last epoch):")
    print("=" * 80)
    print(classification_report(
        all_true,
        all_preds,
        target_names=labels_sorted,
        zero_division=0
    ))

    # ========================================================================
    # --- NEW: SAVE PREDICTIONS TO CSV (YOUR REQUESTED CHANGE) ---
    # ========================================================================
    print(f"\n💾 Saving final epoch predictions to output.csv...")
    
    # Create a copy to avoid SettingWithCopyWarning
    # val_df's order matches the val_loader order because shuffle=False
    output_df = val_df.copy()
    
    # Map prediction IDs to label names
    output_df['predicted_label'] = [id2label[p] for p in all_preds]
    
    # Select relevant columns for the output file
    output_columns = [
        'From', 
        'Subject', 
        'preprocessed_text', 
        TARGET_COLUMN,  # This is the true label column
        'predicted_label'
    ]
    
    # Rename the target column for clarity in the CSV
    output_df.rename(columns={TARGET_COLUMN: 'true_label'}, inplace=True)
    
    # Update the column name in our list
    output_columns[output_columns.index(TARGET_COLUMN)] = 'true_label'
        
    # Save to CSV
    try:
        output_df[output_columns].to_csv("output.csv", index=False)
        print("✅ Predictions saved successfully to output.csv")
    except Exception as e:
        print(f"❌ Error saving predictions: {e}")
        print("   Saving available data anyway...")
        # Fallback in case a column was missing
        output_df.to_csv("output.csv", index=False)

    
    print(f"\n🎉 Training complete! Best model (F1: {best_f1:.4f}) saved to {MODEL_SAVE_PATH}")


# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":
    train_distilbert_model()