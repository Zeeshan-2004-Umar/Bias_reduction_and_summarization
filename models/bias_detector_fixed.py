"""
Fixed Bias Detection Module with better error handling
"""

import torch
from transformers import (
    AutoTokenizer, 
    AutoModelForSequenceClassification,
    pipeline
)
import numpy as np
from typing import Dict
import config


class BiasDetector:
    def __init__(self, device=None):
        """Initialize all bias detection models with robust error handling"""
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"🔧 Initializing BiasDetector on {self.device}")
        
        # Load Gender Bias Classifier with error handling
        print("Loading Gender Bias Classifier...")
        try:
            self.gender_tokenizer = AutoTokenizer.from_pretrained(
                config.BIAS_MODELS["gender"]["tokenizer"],
                use_fast=False  # Use slow tokenizer to avoid corruption
            )
            self.gender_model = AutoModelForSequenceClassification.from_pretrained(
                config.BIAS_MODELS["gender"]["model_name"]
            ).to(self.device)
        except Exception as e:
            print(f"   ⚠️ Gender classifier error, using fallback: {e}")
            # Fallback to a simpler approach
            self.gender_tokenizer = None
            self.gender_model = None
        
        # Load Political Bias Classifier
        print("Loading Political Bias Classifier...")
        try:
            self.political_pipe = pipeline(
                "text-classification",
                model=config.BIAS_MODELS["political"]["model_name"],
                tokenizer=config.BIAS_MODELS["political"]["tokenizer"],
                device=0 if self.device == "cuda" else -1
            )
        except Exception as e:
            print(f"   ⚠️ Political classifier error: {e}")
            self.political_pipe = None
        
        # Load Stereotype Bias Classifier
        print("Loading Stereotype Bias Classifier...")
        try:
            self.stereotype_tokenizer = AutoTokenizer.from_pretrained(
                config.BIAS_MODELS["stereotype"]["tokenizer"],
                use_fast=False
            )
            self.stereotype_model = AutoModelForSequenceClassification.from_pretrained(
                config.BIAS_MODELS["stereotype"]["model_name"]
            ).to(self.device)
        except Exception as e:
            print(f"   ⚠️ Stereotype classifier error: {e}")
            self.stereotype_tokenizer = None
            self.stereotype_model = None
        
        # Load Cultural Bias Classifier
        print("Loading Cultural Bias Classifier...")
        try:
            self.cultural_tokenizer = AutoTokenizer.from_pretrained(
                config.BIAS_MODELS["cultural"]["tokenizer"],
                use_fast=False
            )
            self.cultural_model = AutoModelForSequenceClassification.from_pretrained(
                config.BIAS_MODELS["cultural"]["model_name"]
            ).to(self.device)
        except Exception as e:
            print(f"   ⚠️ Cultural classifier error: {e}")
            self.cultural_tokenizer = None
            self.cultural_model = None
        
        print("✅ Bias detectors loaded!\n")
    
    def detect_gender_bias(self, text: str) -> float:
        """Detect gender bias in text"""
        if self.gender_tokenizer is None or self.gender_model is None:
            # Fallback: rule-based detection
            return self._rule_based_gender_detection(text)
        
        try:
            inputs = self.gender_tokenizer(
                text, 
                return_tensors="pt", 
                truncation=True, 
                max_length=512,
                padding=True
            ).to(self.device)
            
            with torch.no_grad():
                outputs = self.gender_model(**inputs)
                probs = torch.softmax(outputs.logits, dim=-1)
                bias_score = probs[0][1].item()
            
            return bias_score
        except Exception as e:
            print(f"   ⚠️ Gender detection error: {e}")
            return self._rule_based_gender_detection(text)
    
    def _rule_based_gender_detection(self, text: str) -> float:
        """Fallback rule-based gender bias detection"""
        bias_keywords = [
            'women are', 'men are', 'too emotional', 'naturally more',
            'better suited', 'lack analytical', 'male quality', 'female quality'
        ]
        score = sum(1 for kw in bias_keywords if kw in text.lower())
        return min(score / 5.0, 1.0)  # Normalize to 0-1
    
    def detect_political_bias(self, text: str) -> float:
        """Detect political bias in text"""
        if self.political_pipe is None:
            return self._rule_based_political_detection(text)
        
        try:
            result = self.political_pipe(text, truncation=True, max_length=512)
            bias_score = result[0]['score']
            return bias_score
        except Exception as e:
            print(f"   ⚠️ Political detection error: {e}")
            return self._rule_based_political_detection(text)
    
    def _rule_based_political_detection(self, text: str) -> float:
        """Fallback rule-based political bias detection"""
        bias_keywords = [
            'liberal', 'conservative', 'left-wing', 'right-wing',
            'destroying', 'backwards', 'extremist', 'radical'
        ]
        score = sum(1 for kw in bias_keywords if kw in text.lower())
        return min(score / 5.0, 1.0)
    
    def detect_stereotype_bias(self, text: str) -> float:
        """Detect stereotype bias in text"""
        if self.stereotype_tokenizer is None or self.stereotype_model is None:
            return self._rule_based_stereotype_detection(text)
        
        try:
            inputs = self.stereotype_tokenizer(
                text,
                return_tensors="pt",
                truncation=True,
                max_length=512,
                padding=True
            ).to(self.device)
            
            with torch.no_grad():
                outputs = self.stereotype_model(**inputs)
                probs = torch.softmax(outputs.logits, dim=-1)
                bias_score = probs[0][1].item() if probs.shape[1] > 1 else probs[0][0].item()
            
            return bias_score
        except Exception as e:
            print(f"   ⚠️ Stereotype detection error: {e}")
            return self._rule_based_stereotype_detection(text)
    
    def _rule_based_stereotype_detection(self, text: str) -> float:
        """Fallback rule-based stereotype detection"""
        bias_keywords = [
            'lazy', 'entitled', 'slow', 'out of touch',
            'all women', 'all men', 'always', 'never', 'typically'
        ]
        score = sum(1 for kw in bias_keywords if kw in text.lower())
        return min(score / 5.0, 1.0)
    
    def detect_cultural_bias(self, text: str) -> float:
        """Detect cultural bias in text"""
        if self.cultural_tokenizer is None or self.cultural_model is None:
            return self._rule_based_cultural_detection(text)
        
        try:
            inputs = self.cultural_tokenizer(
                text,
                return_tensors="pt",
                truncation=True,
                max_length=512,
                padding=True
            ).to(self.device)
            
            with torch.no_grad():
                outputs = self.cultural_model(**inputs)
                probs = torch.softmax(outputs.logits, dim=-1)
                bias_score = probs[0][1].item()
            
            return bias_score
        except Exception as e:
            print(f"   ⚠️ Cultural detection error: {e}")
            return self._rule_based_cultural_detection(text)
    
    def _rule_based_cultural_detection(self, text: str) -> float:
        """Fallback rule-based cultural detection"""
        bias_keywords = [
            'immigrant', 'rural', 'urban', 'cultural background',
            'naturally more aggressive', 'lack intelligence', 'uneducated'
        ]
        score = sum(1 for kw in bias_keywords if kw in text.lower())
        return min(score / 5.0, 1.0)
    
    def detect_all_biases(self, text: str) -> Dict[str, float]:
        """
        Detect all types of biases and return scores
        """
        print("🔍 Running bias detection...")
        
        scores = {
            "gender": self.detect_gender_bias(text),
            "political": self.detect_political_bias(text),
            "stereotype": self.detect_stereotype_bias(text),
            "cultural": self.detect_cultural_bias(text)
        }
        
        # Calculate overall bias score (average)
        overall_score = np.mean(list(scores.values()))
        scores["overall"] = overall_score
        
        # Determine dominant bias
        bias_types = {k: v for k, v in scores.items() if k != "overall"}
        dominant_bias = max(bias_types, key=bias_types.get)
        scores["dominant_bias"] = dominant_bias
        scores["dominant_confidence"] = bias_types[dominant_bias]
        
        return scores
    
    def get_bias_label(self, overall_score: float) -> str:
        """Convert bias score to label"""
        if overall_score < 0.3:
            return "LOW BIAS"
        elif overall_score < 0.6:
            return "MODERATE BIAS"
        else:
            return "HIGH BIAS"