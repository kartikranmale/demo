"""
Automatic Model Retraining System
- Triggers retraining after 10 feedbacks OR 5 minutes
- Uses feedback data to improve models
- Maintains training history and metrics
"""
import os
import time
import asyncio
import importlib
from datetime import datetime
from typing import Dict
import pandas as pd
from sqlalchemy.orm import Session
from sqlalchemy import Column, Integer, String, Float, DateTime, Boolean, Text, JSON

from api.database import Base
from api.dynamic_learning import UserFeedback
import scripts.newtrain as newtrain_module

# ============================================================================
# DATABASE MODELS
# ============================================================================

class RetrainingLog(Base):
    __tablename__ = "retraining_logs"
    
    id = Column(Integer, primary_key=True, index=True)
    trigger_type = Column(String(50))  # 'feedback_count' or 'time_based' or 'manual'
    feedbacks_used = Column(Integer)
    training_samples = Column(Integer)
    
    priority_accuracy = Column(Float)
    category_accuracy = Column(Float)
    
    training_duration = Column(Float)  # seconds
    started_at = Column(DateTime)
    completed_at = Column(DateTime)
    
    status = Column(String(20))  # 'success', 'failed', 'in_progress'
    error_message = Column(Text, nullable=True)
    
    model_version = Column(String(50))
    metrics = Column(JSON, default=dict)

class RetrainingConfig(Base):
    __tablename__ = "retraining_config"
    
    id = Column(Integer, primary_key=True)
    
    # Thresholds: Default 10 feedbacks OR 5 minutes (0.0833 hours)
    feedback_threshold = Column(Integer, default=10)
    time_threshold_hours = Column(Float, default=0.0833)
    
    # Control
    auto_retrain_enabled = Column(Boolean, default=True)
    last_check = Column(DateTime, default=datetime.now)
    last_retrain = Column(DateTime, nullable=True)
    
    # Counters
    feedbacks_since_retrain = Column(Integer, default=0)
    total_retrains = Column(Integer, default=0)

# ============================================================================
# FEEDBACK COLLECTOR
# ============================================================================

class FeedbackCollector:
    """Collects and prepares feedback data for retraining"""
    
    def __init__(self, db: Session):
        self.db = db
    
    def get_feedback_count_since_retrain(self) -> int:
        """Get number of feedbacks since last retrain"""
        config = self._get_config()
        
        if config.last_retrain:
            count = self.db.query(UserFeedback).filter(
                UserFeedback.timestamp > config.last_retrain
            ).count()
        else:
            count = self.db.query(UserFeedback).count()
        
        return count
    
    def export_feedback_to_training_data(self, output_path: str = "feedback_training.csv") -> str:
        """
        Export feedback to CSV format for retraining
        Combines with existing training data
        """
        # Get all feedbacks
        feedbacks = self.db.query(UserFeedback).all()
        
        if not feedbacks:
            print("⚠️ No feedback data available")
            return None
        
        # Convert to DataFrame
        data = []
        for fb in feedbacks:
            # 1. Infer priority from actions
            priority = 'medium'
            if fb.marked_as_important or fb.marked_as_starred:
                priority = 'high'
            elif fb.marked_as_spam or fb.marked_as_not_important:
                priority = 'low'
            
            # 2. Infer category from labels or content
            category = 'general'
            
            # Helper to check text content
            full_text = f"{fb.subject} {fb.body_snippet} {str(fb.user_labels)}".lower()
            
            if fb.user_labels and len(fb.user_labels) > 0:
                first_label = str(fb.user_labels[0]).lower()
                known_categories = [
                    'academic', 'business', 'competition', 'general', 'internship', 
                    'job_alert', 'opportunity', 'registration', 'student_deals'
                ]
                if first_label in known_categories:
                    category = first_label
                # Fallback mappings
                elif 'job' in first_label: category = 'job_alert'
                elif 'deal' in first_label: category = 'student_deals'
            else:
                # Infer from content if no label
                if 'job' in full_text or 'hiring' in full_text: category = 'job_alert'
                elif 'intern' in full_text: category = 'internship'
                elif 'deal' in full_text or 'offer' in full_text: category = 'student_deals'
                elif 'hackathon' in full_text or 'competition' in full_text: category = 'competition'
                elif 'class' in full_text or 'assignment' in full_text: category = 'academic'
                elif 'invoice' in full_text or 'meeting' in full_text: category = 'business'
            
            data.append({
                'From': fb.sender,
                'Subject': fb.subject,
                'Body': fb.body_snippet,
                'preprocessed_text': f"{fb.subject} {fb.body_snippet}",
                'sender_domain': fb.sender_domain,
                'priority': priority,
                'category': category,
                'source': 'user_feedback',
                'timestamp': fb.timestamp
            })
        
        df = pd.DataFrame(data)
        
        # Combine with existing training data if available
        if os.path.exists("edaifinal.csv"):
            try:
                existing_df = pd.read_csv("edaifinal.csv")
                # Keep only relevant columns to avoid conflicts
                cols = ['From', 'Subject', 'Body', 'preprocessed_text', 'sender_domain', 'priority', 'category']
                
                # Check if columns exist
                if all(col in existing_df.columns for col in cols):
                    existing_df = existing_df[cols]
                    existing_df['source'] = 'original'
                    existing_df['timestamp'] = pd.NaT
                    
                    combined_df = pd.concat([existing_df, df], ignore_index=True)
                    # Remove duplicates based on subject (keep newest feedback)
                    combined_df = combined_df.drop_duplicates(subset=['Subject'], keep='last')
                else:
                    print("⚠️ Original CSV schema mismatch. Using only feedback data.")
                    combined_df = df
            except Exception as e:
                print(f"⚠️ Error reading original CSV: {e}. Using feedback only.")
                combined_df = df
        else:
            combined_df = df
            print(f"📊 Using only feedback data: {len(df)} samples")
        
        # Save
        combined_df.to_csv(output_path, index=False)
        print(f"✅ Training data exported to {output_path}")
        
        return output_path
    
    def _get_config(self) -> RetrainingConfig:
        """Get or create retraining config"""
        config = self.db.query(RetrainingConfig).first()
        if not config:
            config = RetrainingConfig()
            self.db.add(config)
            self.db.commit()
        return config

# ============================================================================
# RETRAINING MANAGER
# ============================================================================

class RetrainingManager:
    """Manages automatic model retraining"""
    
    def __init__(self, db: Session):
        self.db = db
        self.collector = FeedbackCollector(db)
        
    async def check_and_trigger_retrain(self):
        """
        ASYNC method to check thresholds and trigger retraining.
        Called by record_feedback or background task.
        """
        count = self.collector.get_feedback_count_since_retrain()
        config = self.collector._get_config()
        
        # 1. Check Feedback Threshold
        threshold_met = count >= config.feedback_threshold
        
        # 2. Check Time Threshold
        time_met = False
        if config.last_retrain:
            hours_since = (datetime.now() - config.last_retrain).total_seconds() / 3600
            # Ensure proper float comparison
            if hours_since >= float(config.time_threshold_hours):
                time_met = True
        
        # 3. Check Initial Case (First 5 feedbacks ever)
        initial_case = (config.total_retrains == 0 and count >= 5)
        
        if threshold_met or time_met or initial_case:
            reason = f"Count: {count}" if threshold_met else "Time elapsed"
            print(f"\n🚀 Triggering Retrain [{reason}]...")
            await self.trigger_retrain()
            return True
            
        return False
    
    async def trigger_retrain(self, force: bool = False) -> Dict:
        """
        Trigger model retraining (Runs newtrain.py logic)
        """
        config = self.collector._get_config()
        
        # Create retraining log
        log = RetrainingLog(
            trigger_type='manual' if force else 'automatic',
            feedbacks_used=self.collector.get_feedback_count_since_retrain(),
            status='in_progress',
            started_at=datetime.now(),
            model_version=f"v{config.total_retrains + 1}"
        )
        self.db.add(log)
        self.db.commit()
        
        print("\n" + "=" * 80)
        print("🔄 AUTOMATIC MODEL RETRAINING INITIATED")
        print("=" * 80)
        
        try:
            start_time = time.time()
            
            # Step 1: Export feedback to training data
            print("📦 Step 1: Exporting data...")
            training_file = self.collector.export_feedback_to_training_data("retrain_data.csv")
            
            if not training_file:
                raise Exception("No training data available")
            
            log.training_samples = len(pd.read_csv(training_file))
            
            # Step 2: Backup old models
            self._backup_models()
            
            # Step 3: Train PRIORITY model
            print("\n🎯 Step 3: Training PRIORITY model...")
            # Reload module to reset global state (essential for multiple runs)
            importlib.reload(newtrain_module)
            newtrain_module.DATA_PATH = training_file
            newtrain_module.TARGET_COLUMN = 'priority'
            newtrain_module.MODEL_SAVE_PATH = "model_store/email_distilbert_priority_90.pth"
            newtrain_module.train_distilbert_model()
            
            # Step 4: Train CATEGORY model
            print("\n🏷️ Step 4: Training CATEGORY model...")
            importlib.reload(newtrain_module)
            newtrain_module.DATA_PATH = training_file
            newtrain_module.TARGET_COLUMN = 'category'
            newtrain_module.MODEL_SAVE_PATH = "model_store/email_distilbert_category_90.pth"
            newtrain_module.train_distilbert_model()
            
            # Step 5: Evaluate (Basic accuracy on training set tail)
            metrics = self._evaluate_models(training_file)
            log.priority_accuracy = metrics.get('priority_accuracy', 0.0)
            log.category_accuracy = metrics.get('category_accuracy', 0.0)
            log.metrics = metrics
            
            # Complete
            log.completed_at = datetime.now()
            log.training_duration = time.time() - start_time
            log.status = 'success'
            
            # Update config
            config.last_retrain = datetime.now()
            config.feedbacks_since_retrain = 0
            config.total_retrains += 1
            
            self.db.commit()
            
            print("\n" + "=" * 80)
            print("✅ RETRAINING COMPLETED SUCCESSFULLY")
            print("=" * 80)
            
            return {'status': 'success'}
            
        except Exception as e:
            print(f"\n❌ RETRAINING FAILED: {e}")
            log.status = 'failed'
            log.error_message = str(e)
            log.completed_at = datetime.now()
            self.db.commit()
            return {'status': 'failed', 'error': str(e)}
    
    def _backup_models(self):
        """Backup existing models"""
        backup_dir = "model_store/backups"
        os.makedirs(backup_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        for model_type in ['priority', 'category']:
            model_path = f"model_store/email_distilbert_{model_type}_90.pth"
            if os.path.exists(model_path):
                import shutil
                shutil.copy2(model_path, f"{backup_dir}/email_distilbert_{model_type}_{timestamp}.pth")
                print(f"   Backed up {model_type} model")
    
    def _evaluate_models(self, training_file: str) -> Dict:
        """Evaluate newly trained models"""
        metrics = {}
        try:
            df = pd.read_csv(training_file)
            test_size = int(len(df) * 0.2)
            if test_size == 0: test_size = len(df)
            test_df = df.tail(test_size)
            
            from api.ml import get_dual_predictions
            
            correct_priority = 0
            correct_category = 0
            
            for _, row in test_df.iterrows():
                predictions = get_dual_predictions(row['Subject'], row['Body'], row['From'])
                
                # Loose matching
                pred_p = predictions.get('priority', {}).get('label', '').lower()
                true_p = str(row['priority']).lower()
                if pred_p == true_p: correct_priority += 1
                
                pred_c = predictions.get('category', {}).get('label', '').lower()
                true_c = str(row['category']).lower()
                if pred_c == true_c: correct_category += 1
            
            metrics['priority_accuracy'] = correct_priority / len(test_df)
            metrics['category_accuracy'] = correct_category / len(test_df)
            
        except Exception as e:
            print(f"⚠️ Evaluation error: {e}")
            metrics['priority_accuracy'] = 0.0
            metrics['category_accuracy'] = 0.0
        
        return metrics

# ============================================================================
# BACKGROUND TASK
# ============================================================================

async def retraining_background_task(db: Session):
    """
    Background task that checks for retraining triggers
    Runs every 60 seconds (1 minute)
    """
    manager = RetrainingManager(db)
    
    while True:
        try:
            # Check thresholds asynchronously
            await manager.check_and_trigger_retrain()
            
        except Exception as e:
            print(f"❌ Background task error: {e}")
        
        # Wait 60 seconds
        await asyncio.sleep(60)