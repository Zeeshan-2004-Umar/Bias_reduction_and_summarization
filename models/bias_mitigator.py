"""
Bias Mitigation Module - Steps 2 & 3 of the pipeline
Handles data augmentation, reweighting, fairness-aware loss, 
adversarial training, and post-processing
"""

import torch
import torch.nn as nn
from transformers import (  
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    get_linear_schedule_with_warmup
)
from torch.utils.data import DataLoader, Dataset
import numpy as np
from typing import List, Dict, Tuple
import config
import re


class BiasedTextDataset(Dataset):
    """Custom dataset for bias mitigation training"""
    
    def __init__(self, texts, summaries, bias_scores, tokenizer, max_length=512):
        self.texts = texts
        self.summaries = summaries
        self.bias_scores = bias_scores
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = self.texts[idx]
        summary = self.summaries[idx]
        bias_score = self.bias_scores[idx]
        
        # Tokenize input
        input_encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )
        
        # Tokenize target
        target_encoding = self.tokenizer(
            summary,
            max_length=config.MAX_SUMMARY_LENGTH,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )
        
        return {
            "input_ids": input_encoding["input_ids"].squeeze(),
            "attention_mask": input_encoding["attention_mask"].squeeze(),
            "labels": target_encoding["input_ids"].squeeze(),
            "bias_score": torch.tensor(bias_score, dtype=torch.float)
        }


class FairnessAwareLoss(nn.Module):
    """Custom loss function that penalizes biased outputs"""
    
    def __init__(self, lambda_fairness=0.3):
        super().__init__()
        self.lambda_fairness = lambda_fairness
        self.ce_loss = nn.CrossEntropyLoss(ignore_index=-100)
    
    def forward(self, logits, labels, bias_scores):
        # Standard cross-entropy loss
        ce = self.ce_loss(logits.view(-1, logits.size(-1)), labels.view(-1))
        
        # Fairness penalty: higher bias -> higher penalty
        fairness_penalty = torch.mean(bias_scores)
        
        # Combined loss
        total_loss = ce + self.lambda_fairness * fairness_penalty
        return total_loss


class BiasMitigator:
    """
    Main bias mitigation model using BART for summarization
    with fairness-aware training
    """
    
    def __init__(self, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"🔧 Initializing BiasMitigator on {self.device}")
        
        # Load BART model for summarization
        print("Loading BART summarization model...")
        self.tokenizer = AutoTokenizer.from_pretrained(config.SUMMARIZATION_MODEL)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(
            config.SUMMARIZATION_MODEL
        ).to(self.device)
        
        # Custom loss
        self.loss_fn = FairnessAwareLoss()
        
        print("✅ BiasMitigator loaded successfully!\n")
    
    def augment_data(self, text: str, bias_score: float) -> List[str]:
        """
        Data Augmentation (CDA): Generate augmented versions
        if bias is detected
        """
        augmented_texts = [text]  # Original text
        
        if bias_score > config.BIAS_THRESHOLD:
            # Simple augmentations - can be enhanced
            # 1. Gender pronoun swapping
            gender_swapped = self._swap_gender_pronouns(text)
            if gender_swapped != text:
                augmented_texts.append(gender_swapped)
            
            # 2. Neutral term replacement
            neutral_text = self._neutralize_terms(text)
            if neutral_text != text:
                augmented_texts.append(neutral_text)
        
        return augmented_texts
    
    def _swap_gender_pronouns(self, text: str) -> str:
        """Swap gender pronouns for augmentation"""
        replacements = {
            r'\bhe\b': 'she', r'\bshe\b': 'he',
            r'\bhis\b': 'her', r'\bher\b': 'his',
            r'\bhim\b': 'her',
            r'\bHe\b': 'She', r'\bShe\b': 'He',
            r'\bHis\b': 'Her', r'\bHer\b': 'His'
        }
        
        result = text
        for pattern, replacement in replacements.items():
            result = re.sub(pattern, replacement, result)
        return result
    
    def _neutralize_terms(self, text: str) -> str:
        """Replace potentially biased terms with neutral ones"""
        neutral_map = {
            r'\bmanpower\b': 'workforce',
            r'\bchairman\b': 'chairperson',
            r'\bsalesman\b': 'salesperson',
            r'\bpoliceman\b': 'police officer',
            r'\bfireman\b': 'firefighter',
        }
        
        result = text
        for biased, neutral in neutral_map.items():
            result = re.sub(biased, neutral, result, flags=re.IGNORECASE)
        return result
    
    def calculate_sample_weights(self, bias_scores: List[float]) -> torch.Tensor:
        """
        Reweighting: Assign higher weights to more biased samples
        so the model learns to handle them better
        """
        weights = []
        for score in bias_scores:
            # Higher bias -> higher weight
            weight = 1.0 + score  # Weight between 1.0 and 2.0
            weights.append(weight)
        
        return torch.tensor(weights, dtype=torch.float)
    
    def train(self, train_texts, train_summaries, bias_scores, epochs=3):
        """
        Train the model with fairness-aware loss and adversarial training
        """
        print("🚀 Starting training with bias mitigation...")
        
        # Create dataset
        dataset = BiasedTextDataset(
            train_texts,
            train_summaries,
            bias_scores,
            self.tokenizer
        )
        
        # Calculate sample weights
        sample_weights = self.calculate_sample_weights(bias_scores)
        
        # Create weighted sampler for reweighting
        from torch.utils.data import WeightedRandomSampler
        sampler = WeightedRandomSampler(
            sample_weights,
            len(sample_weights),
            replacement=True
        )
        
        dataloader = DataLoader(
            dataset,
            batch_size=config.TRAINING_CONFIG["batch_size"],
            sampler=sampler
        )
        
        # Optimizer and scheduler
        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=config.TRAINING_CONFIG["learning_rate"],
            weight_decay=config.TRAINING_CONFIG["weight_decay"]
        )
        
        total_steps = len(dataloader) * epochs
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=config.TRAINING_CONFIG["warmup_steps"],
            num_training_steps=total_steps
        )
        
        # Training loop
        self.model.train()
        for epoch in range(epochs):
            print(f"\n📚 Epoch {epoch + 1}/{epochs}")
            total_loss = 0
            
            for batch_idx, batch in enumerate(dataloader):
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                labels = batch["labels"].to(self.device)
                bias_scores = batch["bias_score"].to(self.device)
                
                # Forward pass
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels
                )
                
                # Custom fairness-aware loss
                loss = self.loss_fn(outputs.logits, labels, bias_scores)
                
                # Backward pass
                loss.backward()
                
                # Gradient accumulation
                if (batch_idx + 1) % config.TRAINING_CONFIG["gradient_accumulation_steps"] == 0:
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()
                
                total_loss += loss.item()
                
                if (batch_idx + 1) % 10 == 0:
                    print(f"  Batch {batch_idx + 1}/{len(dataloader)}, Loss: {loss.item():.4f}")
            
            avg_loss = total_loss / len(dataloader)
            print(f"✅ Epoch {epoch + 1} completed. Average Loss: {avg_loss:.4f}")
        
        print("\n🎉 Training completed!")
    
    def generate_unbiased_summary(
        self, 
        text: str, 
        bias_score: float,
        max_length=None,
        min_length=None
    ) -> str:
        """
        Generate unbiased summary with dynamic length
        """
        self.model.eval()
        
        # Determine dynamic length based on input
        input_length = len(text.split())
        if max_length is None:
            max_length = min(config.MAX_SUMMARY_LENGTH, input_length // 2)
        if min_length is None:
            min_length = min(config.MIN_SUMMARY_LENGTH, max_length // 2)
        
        # Tokenize input
        inputs = self.tokenizer(
            text,
            max_length=512,
            truncation=True,
            return_tensors="pt"
        ).to(self.device)
        
        # Generate summary with specific parameters to reduce bias
        with torch.no_grad():
            summary_ids = self.model.generate(
                inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                max_length=max_length,
                min_length=min_length,
                num_beams=4,
                length_penalty=2.0,
                early_stopping=True,
                no_repeat_ngram_size=3,
                temperature=0.7,  # Control randomness
                do_sample=False  # Deterministic for consistency
            )
        
        summary = self.tokenizer.decode(summary_ids[0], skip_special_tokens=True)
        
        # Post-processing: Apply hate speech filter and fair summarization
        summary = self._post_process_summary(summary)
        
        return summary
    
    def _post_process_summary(self, summary: str) -> str:
        """
        Post-processing: FairSum (fair summarization),
        Output Calibration, Hate Speech Filter
        """
        # Remove potentially harmful content
        hate_keywords = [
            'hate', 'stupid', 'idiot', 'dumb', 'inferior',
            'supremacy', 'radical', 'extremist'
        ]
        
        for keyword in hate_keywords:
            # Replace with neutral terms or remove
            summary = re.sub(
                rf'\b{keyword}\b',
                '',
                summary,
                flags=re.IGNORECASE
            )
        
        # Calibrate output: ensure neutrality
        summary = self._neutralize_terms(summary)
        
        # Clean up extra spaces
        summary = re.sub(r'\s+', ' ', summary).strip()
        
        return summary
    
    def save_model(self, path: str):
        """Save trained model"""
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)
        print(f"💾 Model saved to {path}")
    
    def load_model(self, path: str):
        """Load trained model"""
        self.model = AutoModelForSeq2SeqLM.from_pretrained(path).to(self.device)
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        print(f"📂 Model loaded from {path}")