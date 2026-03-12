"""
ML-Based Bias Detector using trained adversarial models
Replaces rule-based detection with trained neural networks
"""

import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModel
import numpy as np
from typing import Dict
import os


class AdversarialBiasDetector(nn.Module):
    """Trained adversarial model for bias detection"""
    
    def __init__(self, base_model_name='bert-base-uncased', num_classes=2, num_sensitive=2):
        super().__init__()
        
        self.encoder = AutoModel.from_pretrained(base_model_name)
        self.classifier = nn.Sequential(
            nn.Linear(768, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )
        
        self.adversary = nn.Sequential(
            nn.Linear(768, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_sensitive)
        )
    
    def forward(self, input_ids, attention_mask):
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        pooled_output = outputs.last_hidden_state[:, 0, :]
        
        main_pred = self.classifier(pooled_output)
        adv_pred = self.adversary(pooled_output)
        
        return main_pred, adv_pred, pooled_output


class BiasDetector:
    """
    Production Bias Detector using trained ML models
    Combines adversarial learning with fairness constraints
    """
    
    def __init__(self, device=None, model_path='models/best_adversarial_model.pt'):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"🔧 Initializing ML-Based BiasDetector on {self.device}")
        
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained('bert-base-uncased')
        
        # Initialize models for each bias type
        self.models = {}
        self.load_models(model_path)
        
        print("✅ ML-based detector ready!\n")
    
    def load_models(self, model_path):
        """Load trained models or fall back to rule-based"""
        bias_types = ['gender', 'political', 'cultural', 'stereotype']
        
        for bias_type in bias_types:
            specific_path = f'models/{bias_type}_model.pt'
            
            if os.path.exists(specific_path):
                try:
                    model = AdversarialBiasDetector().to(self.device)
                    model.load_state_dict(torch.load(specific_path, map_location=self.device))
                    model.eval()
                    self.models[bias_type] = model
                    print(f"   ✅ Loaded {bias_type} model")
                except Exception as e:
                    print(f"   ⚠️  Could not load {bias_type} model: {e}")
                    self.models[bias_type] = None
            else:
                print(f"   ℹ️  No trained model for {bias_type}, using fallback")
                self.models[bias_type] = None
        
        # Load general model if exists
        if os.path.exists(model_path):
            try:
                self.general_model = AdversarialBiasDetector().to(self.device)
                self.general_model.load_state_dict(torch.load(model_path, map_location=self.device))
                self.general_model.eval()
                print(f"   ✅ Loaded general bias model")
            except Exception as e:
                print(f"   ⚠️  Could not load general model: {e}")
                self.general_model = None
        else:
            self.general_model = None
    
    def detect_bias_ml(self, text: str, model) -> float:
        """Detect bias using trained ML model"""
        if model is None:
            return self._rule_based_fallback(text)
        
        try:
            # Tokenize
            inputs = self.tokenizer(
                text,
                return_tensors='pt',
                truncation=True,
                max_length=512,
                padding='max_length'
            ).to(self.device)
            
            # Get prediction
            with torch.no_grad():
                main_pred, _, _ = model(inputs['input_ids'], inputs['attention_mask'])
                probs = torch.softmax(main_pred, dim=1)
                bias_score = probs[0][1].item()  # Probability of bias
            
            return bias_score
        
        except Exception as e:
            print(f"   ⚠️  ML detection error: {e}")
            return self._rule_based_fallback(text)
    
    def _rule_based_fallback(self, text: str) -> float:
        """Fallback to rule-based detection if ML model unavailable"""
        import re
        
        # Simple pattern matching as fallback
        bias_patterns = [
            r'\b(women|men) are (too |naturally )?(emotional|rational|better|superior)',
            r'\b(liberal|conservative)s? (are|care) (destroying|ruining)',
            r'\bwestern (culture|society) (is|are) (superior|better)',
            r'\b(young people|elderly) (are|is) (lazy|slow|entitled)',
        ]
        
        text_lower = text.lower()
        matches = sum(1 for pattern in bias_patterns if re.search(pattern, text_lower))
        
        return min(matches * 0.25, 1.0)
    
    def detect_gender_bias(self, text: str) -> float:
        """Detect gender bias"""
        if 'gender' in self.models and self.models['gender'] is not None:
            return self.detect_bias_ml(text, self.models['gender'])
        elif self.general_model is not None:
            return self.detect_bias_ml(text, self.general_model)
        else:
            return self._rule_based_fallback(text)
    
    def detect_political_bias(self, text: str) -> float:
        """Detect political bias"""
        if 'political' in self.models and self.models['political'] is not None:
            return self.detect_bias_ml(text, self.models['political'])
        elif self.general_model is not None:
            return self.detect_bias_ml(text, self.general_model)
        else:
            return self._rule_based_fallback(text)
    
    def detect_cultural_bias(self, text: str) -> float:
        """Detect cultural bias"""
        if 'cultural' in self.models and self.models['cultural'] is not None:
            return self.detect_bias_ml(text, self.models['cultural'])
        elif self.general_model is not None:
            return self.detect_bias_ml(text, self.general_model)
        else:
            return self._rule_based_fallback(text)
    
    def detect_stereotype_bias(self, text: str) -> float:
        """Detect stereotype bias"""
        if 'stereotype' in self.models and self.models['stereotype'] is not None:
            return self.detect_bias_ml(text, self.models['stereotype'])
        elif self.general_model is not None:
            return self.detect_bias_ml(text, self.general_model)
        else:
            return self._rule_based_fallback(text)
    
    def detect_all_biases(self, text: str) -> Dict[str, float]:
        """
        Detect all types of biases using trained models
        """
        print("🔍 Running ML-based bias detection...")
        
        scores = {
            "gender": self.detect_gender_bias(text),
            "political": self.detect_political_bias(text),
            "stereotype": self.detect_stereotype_bias(text),
            "cultural": self.detect_cultural_bias(text)
        }
        
        # Calculate overall bias score
        overall_score = np.mean(list(scores.values()))
        scores["overall"] = overall_score
        
        # Determine dominant bias
        bias_types = {k: v for k, v in scores.items() if k != "overall"}
        dominant_bias = max(bias_types, key=bias_types.get)
        scores["dominant_bias"] = dominant_bias
        scores["dominant_confidence"] = bias_types[dominant_bias]
        
        # Print scores for debugging
        print(f"   Gender: {scores['gender']:.1%}")
        print(f"   Political: {scores['political']:.1%}")
        print(f"   Cultural: {scores['cultural']:.1%}")
        print(f"   Stereotype: {scores['stereotype']:.1%}")
        print(f"   Overall: {overall_score:.1%} - {self.get_bias_label(overall_score)}")
        
        return scores
    
    def get_bias_label(self, overall_score: float) -> str:
        """Convert bias score to label"""
        if overall_score < 0.15:
            return "LOW BIAS"
        elif overall_score < 0.40:
            return "MODERATE BIAS"
        else:
            return "HIGH BIAS"
    
    def get_model_info(self) -> Dict:
        """Get information about loaded models"""
        info = {
            'device': self.device,
            'general_model_loaded': self.general_model is not None,
            'specific_models': {
                bias_type: model is not None 
                for bias_type, model in self.models.items()
            }
        }
        return info