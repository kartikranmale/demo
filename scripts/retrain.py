"""
Dynamic Retraining System - Updated for newtrain.py
- Uses preprocessed_text instead of generating it
- Works with priority/category columns
- Compatible with new model structure
"""
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from transformers import DistilBertTokenizer
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report
import json
import warnings

from api.database import SessionLocal
from api.dynamic_learning import UserFeedback, DynamicLabel

# Import from newtrain.py structure
from scripts.newtrain import (
    EmailDataset,
    HybridDistilBERT,
    build_domain_mapping,
    MAX_LEN,
    BATCH_SIZE,
    LR,
    DEVICE
)

warnings.filterwarnings("ignore", category=UserWarning)

def extract_domain(sender: str) -> str:
    """Extract domain from sender email"""
    import re
    match = re.search(r'@([\w\.-]+)', sender)
    if match:
        return match.group(1).lower().strip()
    return "unknown"

def merge_user_feedback_with_training_data(
    original_data_path="edaifinal.csv",
    base_model_path="model_store/email_distilbert_priority_90.pth",
    new_model_save_path="model_store/email_distilbert_priority_retrained.pth",
    target_column="priority"
):
    """
    Retrain model incorporating user feedback
    Uses preprocessed_text from CSV instead of generating it
    """
    
    print("=" * 80)
    print(f"🔄 Dynamic Retraining System - {target_column.upper()}")
    print("=" * 80)
    
    # Load user feedback from database
    print("\n📊 Loading user feedback...")
    db = SessionLocal()
    
    try:
        feedback_entries = db.query(UserFeedback).all()
        dynamic_labels = db.query(DynamicLabel).all()
        
        if not feedback_entries:
            print("⚠️ No user feedback found. Nothing to retrain.")
            print("💡 Use the system and provide feedback (spam, star, labels) first.")
            return
        
        print(f"   Found {len(feedback_entries)} feedback entries")
        print(f"   Found {len(dynamic_labels)} dynamic labels")
        
        # Convert feedback to DataFrame
        feedback_data = []
        for fb in feedback_entries:
            # Determine label from user action
            if fb.marked_as_spam:
                label = "low"  # Spam = low priority
            elif fb.marked_as_important or fb.marked_as_starred:
                label = "high"  # Important/starred = high priority
            elif fb.user_labels and len(fb.user_labels) > 0:
                # Map user labels to priority if possible
                label = "medium"  # Default to medium
            else:
                label = "medium"
            
            # Create preprocessed text (simple concatenation)
            preprocessed = f"{fb.subject or ''} {fb.body_snippet or ''}".lower().strip()
            
            feedback_data.append({
                "From": fb.sender or "",
                "Subject": fb.subject or "",
                "Body": fb.body_snippet or "",
                "sender_domain": fb.sender_domain or "unknown",
                "preprocessed_text": preprocessed,
                target_column: label
            })
        
        df_feedback = pd.DataFrame(feedback_data)
        print(f"\n   Feedback label distribution:")
        for label, count in df_feedback[target_column].value_counts().items():
            print(f"      {label}: {count}")
        
    finally:
        db.close()
    
    # Load original training data
    print(f"\n📂 Loading original training data from '{original_data_path}'...")
    try:
        df_orig = pd.read_csv(original_data_path)
        
        # Ensure required columns exist
        required_cols = ['From', 'Subject', 'preprocessed_text', 'sender_domain', target_column]
        missing_cols = [col for col in required_cols if col not in df_orig.columns]
        
        if missing_cols:
            print(f"⚠️ Missing columns in original data: {missing_cols}")
            print("   Creating missing columns...")
            
            if 'sender_domain' not in df_orig.columns and 'From' in df_orig.columns:
                df_orig['sender_domain'] = df_orig['From'].apply(extract_domain)
            
            if 'preprocessed_text' not in df_orig.columns:
                print("   ⚠️ 'preprocessed_text' column missing. Creating from Subject + Body...")
                df_orig['preprocessed_text'] = (
                    df_orig['Subject'].fillna('') + ' ' + 
                    df_orig.get('Body', '').fillna('')
                ).str.lower().str.strip()
        
    except FileNotFoundError:
        print("   ⚠️ Original data not found, using only feedback data")
        df_orig = pd.DataFrame()
    
    # Merge datasets
    print("\n🔀 Merging datasets...")
    df_combined = pd.concat([df_orig, df_feedback], ignore_index=True)
    
    # Remove duplicates based on preprocessed_text
    if 'preprocessed_text' in df_combined.columns:
        df_combined.drop_duplicates(subset=['preprocessed_text'], keep='last', inplace=True)
    
    print(f"   Total unique samples: {len(df_combined)}")
    
    # Fill missing values
    df_combined['preprocessed_text'] = df_combined['preprocessed_text'].fillna('')
    df_combined['sender_domain'] = df_combined['sender_domain'].fillna('unknown')
    df_combined[target_column] = df_combined[target_column].fillna('medium')
    
    # Ensure target column is string type
    df_combined[target_column] = df_combined[target_column].astype(str)
    
    # Build domain mapping
    print("\n🌐 Building domain mapping...")
    DOMAIN2ID = build_domain_mapping(df_combined, 'sender_domain')
    df_combined["sender_domain_id"] = df_combined["sender_domain"].map(DOMAIN2ID).fillna(DOMAIN2ID['unknown']).astype(int)
    
    # Create label mappings
    print(f"\n🏷️ Building label mapping from '{target_column}'...")
    labels_sorted = sorted(df_combined[target_column].dropna().unique())
    label2id = {lbl: i for i, lbl in enumerate(labels_sorted)}
    id2label = {v: k for k, v in label2id.items()}
    
    df_combined["label_id"] = df_combined[target_column].map(label2id)
    
    # Handle unmapped labels
    unmapped = df_combined["label_id"].isna()
    if unmapped.any():
        print(f"   ⚠️ {unmapped.sum()} samples with unmapped labels, dropping them")
        df_combined = df_combined.dropna(subset=["label_id"])
    
    df_combined["label_id"] = df_combined["label_id"].astype(int)
    
    print(f"\n   Final label distribution:")
    for label, count in df_combined[target_column].value_counts().items():
        print(f"      {label}: {count}")
    
    # Check if we have enough samples per class
    label_counts = df_combined["label_id"].value_counts()
    min_count = label_counts.min()
    
    if min_count < 2:
        print(f"\n   ⚠️ Warning: Some labels have only {min_count} sample(s)")
        print("   Recommendation: Provide more feedback for better learning")
    
    # Split data
    print("\n📊 Splitting data...")
    if min_count >= 2:
        try:
            train_df, val_df = train_test_split(
                df_combined,
                test_size=0.15,
                random_state=42,
                stratify=df_combined["label_id"]
            )
            print("   ✅ Stratified split successful")
        except ValueError:
            train_df, val_df = train_test_split(df_combined, test_size=0.15, random_state=42)
            print("   ⚠️ Using random split (stratification failed)")
    else:
        train_df, val_df = train_test_split(df_combined, test_size=0.15, random_state=42)
        print("   ⚠️ Using random split (insufficient samples per class)")
    
    # Prepare data loaders
    print("\n🔧 Preparing data loaders...")
    tokenizer = DistilBertTokenizer.from_pretrained("tokenizer_saved")
    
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
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE)
    
    # Load base model or create new
    print(f"\n🧠 Loading base model from {base_model_path}...")
    
    try:
        base_checkpoint = torch.load(base_model_path, map_location=DEVICE)
        
        # Initialize new model with potentially different label count
        model = HybridDistilBERT(
            num_domains=len(DOMAIN2ID),
            num_labels=len(label2id)
        ).to(DEVICE)
        
        # Transfer weights (except final classifier if label count changed)
        old_state = base_checkpoint['model_state']
        new_state = model.state_dict()
        
        transferred = 0
        skipped = 0
        
        for key in old_state.keys():
            if key in new_state and old_state[key].shape == new_state[key].shape:
                new_state[key] = old_state[key]
                transferred += 1
            else:
                skipped += 1
                if skipped <= 5:  # Only print first 5
                    print(f"   ⚠️ Skipped layer {key} (shape mismatch)")
        
        model.load_state_dict(new_state)
        print(f"   ✅ Transferred {transferred} layers, skipped {skipped}")
        
    except FileNotFoundError:
        print(f"   ⚠️ Base model not found, training from scratch")
        model = HybridDistilBERT(
            num_domains=len(DOMAIN2ID),
            num_labels=len(label2id)
        ).to(DEVICE)
    
    # Training setup
    print("\n⚙️ Setting up training...")
    
    # Compute class weights only for labels that actually appear in training data
    unique_train_labels = np.unique(train_df["label_id"].values)
    class_weights = compute_class_weight(
        "balanced",
        classes=unique_train_labels,
        y=train_df["label_id"].values
    )

    # Create a full weight tensor (fill missing labels with 1.0)
    weights_array = np.ones(len(label2id), dtype=np.float32)
    for i, lbl in enumerate(unique_train_labels):
        weights_array[lbl] = class_weights[i]

    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(weights_array, dtype=torch.float).to(DEVICE)
    )
    
    # Use smaller learning rate for fine-tuning
    optimizer = optim.AdamW(model.parameters(), lr=LR / 2)
    
    # Training loop (3 epochs for fine-tuning)
    RETRAIN_EPOCHS = 3
    
    print(f"\n🎯 Starting retraining for {RETRAIN_EPOCHS} epochs...")
    print(f"   Training samples: {len(train_df)}")
    print(f"   Validation samples: {len(val_df)}")
    print(f"   Number of labels: {len(label2id)}")
    
    for epoch in range(1, RETRAIN_EPOCHS + 1):
        print(f"\n📘 Epoch {epoch}/{RETRAIN_EPOCHS}")
        
        # Training
        model.train()
        total_loss = 0.0
        
        for batch_idx, batch in enumerate(train_loader):
            input_ids = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            domain_id = batch["domain_id"].to(DEVICE)
            labels = batch["labels"].to(DEVICE)
            
            optimizer.zero_grad()
            outputs = model(input_ids, attention_mask, domain_id)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            
            if (batch_idx + 1) % 5 == 0:
                print(f"   Batch {batch_idx + 1}/{len(train_loader)} - Loss: {loss.item():.4f}")
        
        avg_loss = total_loss / len(train_loader)
        print(f"\n   Train Loss: {avg_loss:.4f}")
    
    # Validation
    print("\n📊 Evaluating on validation set...")
    model.eval()
    all_preds = []
    all_true = []
    
    with torch.no_grad():
        for batch in val_loader:
            input_ids = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            domain_id = batch["domain_id"].to(DEVICE)
            labels = batch["labels"].to(DEVICE)
            
            outputs = model(input_ids, attention_mask, domain_id)
            preds = torch.argmax(outputs, dim=1)
            
            all_preds.extend(preds.cpu().tolist())
            all_true.extend(labels.cpu().tolist())
    
    # Classification report
    print("\n" + "=" * 80)
    print("📈 Validation Report:")
    print("=" * 80)
    
    # Get unique labels that appear in predictions
    unique_labels_in_data = sorted(set(all_true + all_preds))
    target_names = [id2label[i] for i in unique_labels_in_data]
    
    print(classification_report(
        all_true,
        all_preds,
        labels=unique_labels_in_data,
        target_names=target_names,
        zero_division=0
    ))
    
    # Save retrained model
    print("\n💾 Saving retrained model...")
    
    torch.save({
        "model_state": model.state_dict(),
        "label2id": label2id,
        "id2label": id2label,
        "DOMAIN2ID": DOMAIN2ID,
        "training_info": {
            "retrain_date": pd.Timestamp.now().isoformat(),
            "feedback_samples": len(df_feedback),
            "total_samples": len(df_combined),
            "num_labels": len(label2id),
            "labels": labels_sorted,
            "target_column": target_column
        }
    }, new_model_save_path)
    
    print(f"   ✅ Model saved to: {new_model_save_path}")
    
    # Save updated label documentation
    label_doc_path = "model_store/retrained_labels.json"
    with open(label_doc_path, 'w') as f:
        json.dump({
            "target_column": target_column,
            "labels": labels_sorted,
            "label_distribution": df_combined[target_column].value_counts().to_dict(),
            "feedback_contribution": len(df_feedback),
            "retrain_date": pd.Timestamp.now().isoformat()
        }, f, indent=2)
    
    print(f"   📄 Label info saved to: {label_doc_path}")
    
    # Instructions
    print("\n" + "=" * 80)
    print("✅ RETRAINING COMPLETE!")
    print("=" * 80)
    print("\n📌 Next Steps:")
    print(f"   1. Update MODEL_PATH in api/ml.py to: '{new_model_save_path}'")
    print("   2. Restart the FastAPI server")
    print("   3. Continue providing feedback - system will keep learning!")
    print("\n💡 The model now understands these labels:")
    for label in labels_sorted:
        count = df_combined[df_combined[target_column] == label].shape[0]
        print(f"   • {label}: {count} samples")
    
    print("\n🎉 Your feedback has been successfully incorporated into the model!")

def quick_retrain(target="priority"):
    """Quick retrain with default settings"""
    if target == "priority":
        merge_user_feedback_with_training_data(
            base_model_path="model_store/email_distilbert_priority_90.pth",
            new_model_save_path="model_store/email_distilbert_priority_retrained.pth",
            target_column="priority"
        )
    elif target == "category":
        merge_user_feedback_with_training_data(
            base_model_path="model_store/email_distilbert_category_90.pth",
            new_model_save_path="model_store/email_distilbert_category_retrained.pth",
            target_column="category"
        )

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Retrain email model with user feedback")
    parser.add_argument(
        "--original-data",
        default="edaifinal.csv",
        help="Path to original training data CSV"
    )
    parser.add_argument(
        "--base-model",
        default="model_store/email_distilbert_priority_90.pth",
        help="Path to base model"
    )
    parser.add_argument(
        "--output-model",
        default="model_store/email_distilbert_priority_retrained.pth",
        help="Path to save retrained model"
    )
    parser.add_argument(
        "--target",
        default="priority",
        choices=["priority", "category"],
        help="Target column to train (priority or category)"
    )
    
    args = parser.parse_args()
    
    merge_user_feedback_with_training_data(
        original_data_path=args.original_data,
        base_model_path=args.base_model,
        new_model_save_path=args.output_model,
        target_column=args.target
    )