"""
Dynamic Training System - No Predefined Labels
- AI generates labels from email content
- Continuously learns and updates labels
- Integrates with user feedback system
"""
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
import google.generativeai as genai

# ============================================================================
# CONFIGURATION
# ============================================================================

DATA_PATH = r"emails_preprocessed.csv"  
MODEL_SAVE_PATH = "model_store/email_distilbert_hybrid_dynamic.pth"
TOKENIZER_SAVE_DIR = "tokenizer_saved"
MAX_LEN = 256
BATCH_SIZE = 16
EPOCHS = 3
FREEZE_EPOCHS = 1
LR = 2e-5
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Initialize Gemini for AI labeling
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
if GEMINI_API_KEY:
    genai.configure(api_key=GEMINI_API_KEY)
    gemini_model = genai.GenerativeModel('gemini-2.5-flash')
else:
    print("⚠️ Warning: GEMINI_API_KEY not set. AI labeling will be disabled.")
    gemini_model = None

# ============================================================================
# AI-POWERED LABEL GENERATION
# ============================================================================

class AILabelGenerator:
    """Generate labels using AI instead of predefined rules"""
    
    def __init__(self, model):
        self.model = model
        self.label_cache = {}
        self.label_patterns = defaultdict(list)
    
    def generate_labels_batch(self, emails: List[Dict], batch_size: int = 10) -> List[str]:
        """Generate labels for batch of emails using AI"""
        if not self.model:
            return self._fallback_labeling(emails)
        
        labels = []
        
        for i in range(0, len(emails), batch_size):
            batch = emails[i:i+batch_size]
            batch_labels = self._generate_labels_ai(batch)
            labels.extend(batch_labels)
        
        return labels
    
    def _generate_labels_ai(self, emails: List[Dict]) -> List[str]:
        """Use Gemini to generate appropriate labels"""
        try:
            # Build prompt with multiple emails
            email_summaries = []
            for idx, email in enumerate(emails):
                subject = email.get('subject', '')[:100]
                body = email.get('body', '')[:200]
                sender = email.get('sender', '')
                
                email_summaries.append(f"Email {idx+1}:\nSubject: {subject}\nFrom: {sender}\nBody: {body}")
            
            prompt = f"""Analyze these emails and assign ONE appropriate label to each.
Labels should be:
- Single word or short phrase (2-3 words max)
- Descriptive of content/purpose
- Consistent across similar emails
- Examples: "meeting", "invoice", "newsletter", "urgent-request", "project-update", "personal", etc.

{chr(10).join(email_summaries[:10])}

Return ONLY a comma-separated list of labels in order, one per email.
Format: label1, label2, label3, ...
Labels:"""
            
            response = self.model.generate_content(
                prompt,
                generation_config=genai.types.GenerationConfig(
                    temperature=0.3,
                    max_output_tokens=200
                )
            )
            
            text = self._extract_text(response)
            
            # Parse labels
            generated_labels = [l.strip().lower().replace(' ', '-') for l in text.split(',')]
            
            # Normalize labels
            normalized = []
            for label in generated_labels[:len(emails)]:
                # Clean label
                label = re.sub(r'[^a-z0-9-]', '', label)
                if len(label) > 30:
                    label = label[:30]
                normalized.append(label if label else 'general')
            
            # Pad if needed
            while len(normalized) < len(emails):
                normalized.append('general')
            
            # Update patterns
            for email, label in zip(emails, normalized):
                self._update_label_patterns(email, label)
            
            return normalized
            
        except Exception as e:
            print(f"AI labeling error: {e}")
            return self._fallback_labeling(emails)
    
    def _fallback_labeling(self, emails: List[Dict]) -> List[str]:
        """Fallback to keyword-based labeling if AI fails"""
        labels = []
        
        for email in emails:
            text = f"{email.get('subject', '')} {email.get('body', '')}".lower()
            sender = email.get('sender', '').lower()
            
            # Priority-based keywords
            if any(word in text for word in ['urgent', 'asap', 'critical', 'immediate']):
                label = 'urgent'
            elif any(word in text for word in ['meeting', 'call', 'zoom', 'schedule']):
                label = 'meeting'
            elif any(word in text for word in ['invoice', 'payment', 'bill', 'receipt']):
                label = 'invoice'
            elif any(word in text for word in ['deadline', 'due', 'submission']):
                label = 'deadline'
            elif any(word in text for word in ['update', 'status', 'report']):
                label = 'update'
            elif any(word in text for word in ['newsletter', 'subscription', 'unsubscribe']):
                label = 'newsletter'
            elif 'noreply' in sender or 'no-reply' in sender:
                label = 'automated'
            else:
                label = 'general'
            
            labels.append(label)
        
        return labels
    
    def _update_label_patterns(self, email: Dict, label: str):
        """Learn patterns for each label"""
        text = f"{email.get('subject', '')} {email.get('body', '')}".lower()
        words = re.findall(r'\b\w+\b', text)
        
        # Store top keywords for this label
        word_freq = defaultdict(int)
        for word in words:
            if len(word) > 3:  # Skip short words
                word_freq[word] += 1
        
        top_words = sorted(word_freq.items(), key=lambda x: x[1], reverse=True)[:5]
        self.label_patterns[label].extend([w[0] for w in top_words])
        
        # Keep only unique patterns
        self.label_patterns[label] = list(set(self.label_patterns[label]))[:20]
    
    def _extract_text(self, response) -> str:
        """Extract text from Gemini response"""
        try:
            if hasattr(response, 'text'):
                return response.text.strip()
            if hasattr(response, 'candidates') and response.candidates:
                parts = response.candidates[0].content.parts
                return ''.join([p.text for p in parts if hasattr(p, 'text')]).strip()
        except:
            pass
        return ""
    
    def get_label_patterns(self) -> Dict[str, List[str]]:
        """Return learned patterns for each label"""
        return dict(self.label_patterns)

# ============================================================================
# TEXT PREPROCESSING
# ============================================================================

def clean_text_for_model(text: str) -> str:
    """Clean email text for model input"""
    if pd.isna(text):
        return ""
    
    text = str(text)
    
    # Remove URLs
    text = re.sub(r'http\S+', ' ', text)
    
    # Remove emails
    text = re.sub(r'\S+@\S+', ' ', text)
    
    # Remove special characters except spaces
    text = re.sub(r'[^a-zA-Z0-9\s]', ' ', text)
    
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text)
    
    return text.strip().lower()

# ============================================================================
# DATASET & MODEL (Same as before)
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
        enc = self.tokenizer(
            self.texts[idx],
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
# DOMAIN ENCODING
# ============================================================================

def extract_domain(sender: str) -> str:
    """Extract domain from sender email"""
    match = re.search(r'@([\w\.-]+)', sender)
    if match:
        return match.group(1).lower().strip()
    return "unknown"

def build_domain_mapping(df: pd.DataFrame) -> Dict[str, int]:
    """Build dynamic domain mapping"""
    domains = df['sender_domain'].value_counts()
    
    # Keep domains with at least 2 occurrences
    frequent_domains = domains[domains >= 2].index.tolist()
    
    # Add unknown for rare domains
    domain2id = {d: i for i, d in enumerate(sorted(frequent_domains))}
    domain2id['unknown'] = len(domain2id)
    
    return domain2id

# ============================================================================
# MAIN TRAINING FUNCTION
# ============================================================================

def train_dynamic_model():
    """Train model with AI-generated labels"""
    
    print("=" * 80)
    print("🚀 SynapMail IQ - Dynamic Training System")
    print("=" * 80)
    
    # Load data
    print("\n📂 Loading data...")
    try:
        df = pd.read_csv(DATA_PATH)
    except FileNotFoundError:
        print(f"❌ Error: Data file not found at '{DATA_PATH}'")
        return
    
    # Clean text
    print("🧹 Cleaning text...")
    df["text"] = (df["Subject"].fillna("") + " " + df["Body"].fillna("")).apply(clean_text_for_model)
    
    # Extract domains
    print("🌐 Processing sender domains...")
    df["sender_domain"] = df["From"].apply(extract_domain)
    
    # Build domain mapping
    DOMAIN2ID = build_domain_mapping(df)
    df["sender_domain_id"] = df["sender_domain"].map(DOMAIN2ID).fillna(DOMAIN2ID['unknown']).astype(int)
    
    # AI-POWERED LABELING
    print("\n🤖 Generating labels using AI...")
    label_generator = AILabelGenerator(gemini_model)
    
    # Prepare emails for labeling
    emails_for_labeling = [
        {
            'subject': row['Subject_clean'],
            'body': row['Body_clean'],
            'sender': row['From']
        }
        for _, row in df.iterrows()
    ]
    
    # Generate labels
    print("   Processing in batches...")
    df["label"] = label_generator.generate_labels_batch(emails_for_labeling, batch_size=20)
    
    # Show label distribution
    print("\n📊 Generated Label Distribution:")
    label_counts = df["label"].value_counts()
    for label, count in label_counts.items():
        print(f"   {label}: {count}")
    
    # Save label patterns
    label_patterns = label_generator.get_label_patterns()
    print(f"\n💡 Learned {len(label_patterns)} label patterns")
    
    # Create label mappings
    labels_sorted = sorted(df["label"].unique())
    label2id = {lbl: i for i, lbl in enumerate(labels_sorted)}
    id2label = {v: k for k, v in label2id.items()}
    df["label_id"] = df["label"].map(label2id)
    
    print(f"\n✅ Total unique labels: {len(labels_sorted)}")
    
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
        # If stratification fails (some labels have only 1 sample)
        print("   ⚠️ Stratification not possible, using random split")
        train_df, val_df = train_test_split(df, test_size=0.2, random_state=42)
    
    # Prepare data loaders
    print("🔧 Preparing data loaders...")
    tokenizer = DistilBertTokenizer.from_pretrained("distilbert-base-uncased")
    
    train_ds = EmailDataset(
        train_df["text"].tolist(),
        train_df["sender_domain_id"].tolist(),
        train_df["label_id"].tolist(),
        tokenizer,
        MAX_LEN
    )
    
    val_ds = EmailDataset(
        val_df["text"].tolist(),
        val_df["sender_domain_id"].tolist(),
        val_df["label_id"].tolist(),
        tokenizer,
        MAX_LEN
    )
    
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)
    
    # Initialize model
    print("🧠 Initializing model...")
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
    print(f"   Device: {DEVICE}")
    print(f"   Training samples: {len(train_df)}")
    print(f"   Validation samples: {len(val_df)}")
    
    def set_bert_requires_grad(m: nn.Module, flag: bool):
        for p in m.bert.parameters():
            p.requires_grad = flag
    
    for epoch in range(1, EPOCHS + 1):
        # Freeze/unfreeze BERT
        if epoch <= FREEZE_EPOCHS:
            set_bert_requires_grad(model, False)
            print(f"\n📘 Epoch {epoch}/{EPOCHS} - BERT layers FROZEN")
        else:
            set_bert_requires_grad(model, True)
            print(f"\n📗 Epoch {epoch}/{EPOCHS} - BERT layers UNFROZEN")
        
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
            clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            
            total_loss += loss.item()
            
            if (batch_idx + 1) % 10 == 0:
                print(f"   Batch {batch_idx + 1}/{len(train_loader)} - Loss: {loss.item():.4f}")
        
        avg_loss = total_loss / len(train_loader)
        
        # Validation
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
        
        f1 = f1_score(all_true, all_preds, average='macro')
        
        print(f"\n   📊 Epoch {epoch} Results:")
        print(f"      Train Loss: {avg_loss:.4f}")
        print(f"      Val Macro F1: {f1:.4f}")
        
        # Classification report for last epoch
        if epoch == EPOCHS:
            print("\n" + "=" * 80)
            print("📈 Final Validation Report:")
            print("=" * 80)
            print(classification_report(
                all_true,
                all_preds,
                target_names=labels_sorted,
                zero_division=0
            ))
    
    # Save model
    print("\n💾 Saving model...")
    os.makedirs(os.path.dirname(MODEL_SAVE_PATH) or ".", exist_ok=True)
    
    torch.save({
        "model_state": model.state_dict(),
        "label2id": label2id,
        "id2label": id2label,
        "DOMAIN2ID": DOMAIN2ID,
        "label_patterns": label_patterns,
        "training_info": {
            "epochs": EPOCHS,
            "num_labels": len(label2id),
            "num_domains": len(DOMAIN2ID),
            "training_date": pd.Timestamp.now().isoformat()
        }
    }, MODEL_SAVE_PATH)
    
    # Save tokenizer
    tokenizer.save_pretrained(TOKENIZER_SAVE_DIR)
    
    print(f"\n✅ Model saved to: {MODEL_SAVE_PATH}")
    print(f"✅ Tokenizer saved to: {TOKENIZER_SAVE_DIR}")
    print(f"\n🎉 Training complete! Model has {len(label2id)} dynamic labels.")
    
    # Save label documentation
    label_doc_path = "model_store/dynamic_labels.json"
    import json
    with open(label_doc_path, 'w') as f:
        json.dump({
            "labels": labels_sorted,
            "label_counts": label_counts.to_dict(),
            "label_patterns": label_patterns
        }, f, indent=2)
    
    print(f"📝 Label documentation saved to: {label_doc_path}")

# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":
    train_dynamic_model()