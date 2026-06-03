# api/ml.py - Dual Model System
import warnings
warnings.filterwarnings('ignore', category=FutureWarning)

import re
import torch
import numpy as np
import pandas as pd
from typing import List, Dict
from transformers import DistilBertTokenizer
from lime.lime_text import LimeTextExplainer

# Import from newtrain.py structure
from scripts.newtrain import HybridDistilBERT, MAX_LEN, DEVICE

# --- Dual Model & Tokenizer Loading ---
PRIORITY_MODEL_PATH = "model_store/email_distilbert_priority_90.pth"
CATEGORY_MODEL_PATH = "model_store/email_distilbert_category_90.pth"
TOKENIZER_DIR = "tokenizer_saved"

# Priority Model
try:
    priority_checkpoint = torch.load(PRIORITY_MODEL_PATH, map_location=DEVICE)
    priority_label2id = priority_checkpoint['label2id']
    priority_id2label = priority_checkpoint['id2label']
    priority_DOMAIN2ID = priority_checkpoint['DOMAIN2ID']
    priority_UNK_DOMAIN_ID = priority_DOMAIN2ID.get("unknown", 0)

    tokenizer = DistilBertTokenizer.from_pretrained(TOKENIZER_DIR)
    priority_model = HybridDistilBERT(
        num_domains=len(priority_DOMAIN2ID), 
        num_labels=len(priority_label2id)
    ).to(DEVICE)
    priority_model.load_state_dict(priority_checkpoint['model_state'])
    priority_model.eval()
    print("✅ Priority Model loaded successfully!")
    print(f"   Priority Labels: {list(priority_id2label.values())}")
except FileNotFoundError as e:
    print(f"🚨 Error loading priority model: {e}")
    priority_model = None
    priority_label2id = {}
    priority_id2label = {}
    priority_DOMAIN2ID = {'unknown': 0}
    priority_UNK_DOMAIN_ID = 0

# Category Model
try:
    category_checkpoint = torch.load(CATEGORY_MODEL_PATH, map_location=DEVICE)
    category_label2id = category_checkpoint['label2id']
    category_id2label = category_checkpoint['id2label']
    category_DOMAIN2ID = category_checkpoint['DOMAIN2ID']
    category_UNK_DOMAIN_ID = category_DOMAIN2ID.get("unknown", 0)

    category_model = HybridDistilBERT(
        num_domains=len(category_DOMAIN2ID), 
        num_labels=len(category_label2id)
    ).to(DEVICE)
    category_model.load_state_dict(category_checkpoint['model_state'])
    category_model.eval()
    print("✅ Category Model loaded successfully!")
    print(f"   Category Labels: {list(category_id2label.values())}")
except FileNotFoundError as e:
    print(f"⚠️ Warning: Category model not found: {e}")
    print("   System will work with priority model only")
    category_model = None
    category_label2id = {}
    category_id2label = {}
    category_DOMAIN2ID = {'unknown': 0}
    category_UNK_DOMAIN_ID = 0

# --- LIME Explainer Setup ---
priority_explainer = LimeTextExplainer(class_names=list(priority_label2id.keys())) if priority_model else None
category_explainer = LimeTextExplainer(class_names=list(category_label2id.keys())) if category_model else None

def encode_domain(sender_full: str, domain_mapping: dict, unk_id: int) -> int:
    """Extract domain from sender and encode it"""
    domain_match = re.search(r"@([\w\.-]+)", sender_full)
    domain = domain_match.group(1).lower().strip() if domain_match else "unknown"
    return domain_mapping.get(domain, unk_id)

def clean_text_for_model(text: str) -> str:
    """Clean email text for model input"""
    if not text or pd.isna(text):
        return ""
    
    text = str(text).lower().strip()
    
    # Remove URLs
    text = re.sub(r'http\S+', ' ', text)
    
    # Remove emails
    text = re.sub(r'\S+@\S+', ' ', text)
    
    # Remove special characters except spaces
    text = re.sub(r'[^a-z0-9\s]', ' ', text)
    
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text)
    
    return text.strip()

def make_prediction_func_for_lime(domain_id_int: int, model, is_priority=True):
    """Create prediction function for LIME"""
    def predict_proba(texts: List[str]) -> np.ndarray:
        model.eval()
        enc = tokenizer(texts, truncation=True, padding="max_length", max_length=MAX_LEN, return_tensors="pt")
        with torch.no_grad():
            logits = model(
                enc["input_ids"].to(DEVICE),
                enc["attention_mask"].to(DEVICE),
                torch.tensor([domain_id_int] * len(texts), dtype=torch.long).to(DEVICE)
            )
            return torch.softmax(logits, dim=1).cpu().numpy()
    return predict_proba

def get_lime_explanation(text: str, sender: str, model_type: str = "priority") -> List[Dict]:
    """Generate LIME explanation for model prediction"""
    if model_type == "priority" and priority_model:
        domain_id = encode_domain(sender, priority_DOMAIN2ID, priority_UNK_DOMAIN_ID)
        pred_func = make_prediction_func_for_lime(domain_id, priority_model, True)
        probs = pred_func([text])[0]
        pred_label_id = np.argmax(probs)
        
        explanation = priority_explainer.explain_instance(
            text, pred_func, num_features=8, labels=[pred_label_id]
        )
        return [
            {"token": token, "weight": float(weight)}
            for token, weight in explanation.as_list(label=pred_label_id) if weight > 0
        ]
    elif model_type == "category" and category_model:
        domain_id = encode_domain(sender, category_DOMAIN2ID, category_UNK_DOMAIN_ID)
        pred_func = make_prediction_func_for_lime(domain_id, category_model, False)
        probs = pred_func([text])[0]
        pred_label_id = np.argmax(probs)
        
        explanation = category_explainer.explain_instance(
            text, pred_func, num_features=8, labels=[pred_label_id]
        )
        return [
            {"token": token, "weight": float(weight)}
            for token, weight in explanation.as_list(label=pred_label_id) if weight > 0
        ]
    return []

def compute_rule_score(sender: str, subject: str, body: str, vip_domains: set = None) -> tuple:
    """
    Compute rule-based score for priority
    Returns (score, reason)
    """
    if vip_domains is None:
        vip_domains = set()
    
    score = 0.5  # Base score
    reasons = []
    
    text = f"{subject} {body}".lower()
    sender_lower = sender.lower()
    
    # Check VIP domains
    for vip in vip_domains:
        if vip.lower() in sender_lower:
            score += 0.3
            reasons.append(f"From VIP domain: {vip}")
            break
    
    # Urgent keywords
    urgent_keywords = ['urgent', 'asap', 'critical', 'immediate', 'important']
    found_urgent = [kw for kw in urgent_keywords if kw in text]
    if found_urgent:
        score += 0.2
        reasons.append(f"Contains urgent keywords: {', '.join(found_urgent)}")
    
    # Deadline keywords
    deadline_keywords = ['deadline', 'due', 'submit', 'submission']
    found_deadlines = [kw for kw in deadline_keywords if kw in text]
    if found_deadlines:
        score += 0.15
        reasons.append("Mentions deadlines")
    
    # Action verbs
    action_verbs = ['please', 'need', 'must', 'should', 'require']
    found_actions = [av for av in action_verbs if av in text]
    if found_actions:
        score += 0.1
        reasons.append("Contains action items")
    
    # Spam indicators (reduce score)
    spam_keywords = ['unsubscribe', 'newsletter', 'no-reply', 'noreply']
    found_spam = [kw for kw in spam_keywords if kw in sender_lower or kw in text]
    if found_spam:
        score -= 0.2
        reasons.append("Contains spam indicators")
    
    score = max(0.0, min(1.0, score))  # Clamp to [0, 1]
    
    reason_sentence = " | ".join(reasons) if reasons else "Standard email"
    
    return score, reason_sentence

# --- Main Analysis Function ---
async def analyze_email_priority(subject: str, body: str, sender: str, user_settings: dict) -> dict:
    """
    Analyze email using BOTH priority and category models
    
    Returns:
        dict with priority prediction, category prediction, combined scores
    """
    # Clean and prepare text
    text = clean_text_for_model(f"{subject or ''} {body or ''}")
    
    result = {
        "pred_label": "medium",  # Default
        "final_score": 0.5,
        "reason": "No model available",
        "priority": {},
        "category": {},
        "ml_confidence": 0.5,
        "rule_score": 0.5
    }
    
    # Get rule-based score (for priority)
    vip_senders = set(user_settings.get('vip_senders', []))
    rule_score, reason_sentence = compute_rule_score(
        sender, subject, body, vip_domains=vip_senders
    )
    result["rule_score"] = rule_score
    
    # --- PRIORITY PREDICTION ---
    if priority_model:
        priority_dom_id = encode_domain(sender, priority_DOMAIN2ID, priority_UNK_DOMAIN_ID)
        
        with torch.no_grad():
            enc = tokenizer(text, truncation=True, padding="max_length", max_length=MAX_LEN, return_tensors="pt")
            logits = priority_model(
                enc["input_ids"].to(DEVICE),
                enc["attention_mask"].to(DEVICE),
                torch.tensor([priority_dom_id], dtype=torch.long).to(DEVICE)
            )
            probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
            pred_id = int(np.argmax(probs))
        
        priority_ml_score = float(np.max(probs))
        priority_label = priority_id2label[pred_id]
        
        # Map priority labels to scores
        priority_mapping = {
            'high': 0.85,
            'medium': 0.5,
            'low': 0.25
        }
        
        label_score = priority_mapping.get(priority_label.lower(), 0.5)
        
        # Combine ML + rules + label mapping
        combined_priority_score = 0.5 * label_score + 0.3 * priority_ml_score + 0.2 * rule_score
        
        result["priority"] = {
            "label": priority_label,
            "ml_score": priority_ml_score,
            "label_score": label_score,
            "combined_score": combined_priority_score,
            "confidence": priority_ml_score
        }
        
        # Set main result values
        result["pred_label"] = priority_label
        result["final_score"] = min(combined_priority_score, 1.0)
        result["ml_confidence"] = priority_ml_score
        result["reason"] = reason_sentence or f"Priority: {priority_label}"
    
    # --- CATEGORY PREDICTION ---
    if category_model:
        category_dom_id = encode_domain(sender, category_DOMAIN2ID, category_UNK_DOMAIN_ID)
        
        with torch.no_grad():
            enc = tokenizer(text, truncation=True, padding="max_length", max_length=MAX_LEN, return_tensors="pt")
            logits = category_model(
                enc["input_ids"].to(DEVICE),
                enc["attention_mask"].to(DEVICE),
                torch.tensor([category_dom_id], dtype=torch.long).to(DEVICE)
            )
            probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
            pred_id = int(np.argmax(probs))
        
        category_ml_score = float(np.max(probs))
        category_label = category_id2label[pred_id]
        
        # Get top 3 categories with probabilities
        top_3_indices = np.argsort(probs)[-3:][::-1]
        top_categories = [
            {
                "label": category_id2label[int(idx)],
                "confidence": float(probs[idx])
            }
            for idx in top_3_indices
        ]
        
        result["category"] = {
            "label": category_label,
            "confidence": category_ml_score,
            "top_3": top_categories
        }
        
        # Enhance reason with category
        result["reason"] = f"{result['reason']} | Category: {category_label}"
    
    return result

# Helper function to get both model predictions separately
def get_dual_predictions(subject: str, body: str, sender: str) -> Dict:
    """
    Get separate predictions from both models without combining
    Useful for analysis and comparison
    """
    text = clean_text_for_model(f"{subject or ''} {body or ''}")
    
    predictions = {
        "priority": None,
        "category": None
    }
    
    # Priority prediction
    if priority_model:
        priority_dom_id = encode_domain(sender, priority_DOMAIN2ID, priority_UNK_DOMAIN_ID)
        with torch.no_grad():
            enc = tokenizer(text, truncation=True, padding="max_length", max_length=MAX_LEN, return_tensors="pt")
            logits = priority_model(
                enc["input_ids"].to(DEVICE),
                enc["attention_mask"].to(DEVICE),
                torch.tensor([priority_dom_id], dtype=torch.long).to(DEVICE)
            )
            probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
            pred_id = int(np.argmax(probs))
        
        predictions["priority"] = {
            "label": priority_id2label[pred_id],
            "confidence": float(np.max(probs)),
            "all_probabilities": {
                priority_id2label[i]: float(probs[i])
                for i in range(len(probs))
            }
        }
    
    # Category prediction
    if category_model:
        category_dom_id = encode_domain(sender, category_DOMAIN2ID, category_UNK_DOMAIN_ID)
        with torch.no_grad():
            enc = tokenizer(text, truncation=True, padding="max_length", max_length=MAX_LEN, return_tensors="pt")
            logits = category_model(
                enc["input_ids"].to(DEVICE),
                enc["attention_mask"].to(DEVICE),
                torch.tensor([category_dom_id], dtype=torch.long).to(DEVICE)
            )
            probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
            pred_id = int(np.argmax(probs))
        
        predictions["category"] = {
            "label": category_id2label[pred_id],
            "confidence": float(np.max(probs)),
            "all_probabilities": {
                category_id2label[i]: float(probs[i])
                for i in range(len(probs))
            }
        }
    
    return predictions