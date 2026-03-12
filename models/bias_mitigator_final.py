"""
Final Bias Mitigator using properly trained debiasing model
"""

import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import os


class FinalBiasMitigator:
    """
    Uses a model specifically trained on debiasing data
    """
    
    def __init__(self, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"🔧 Initializing FinalBiasMitigator on {self.device}")
        
        # Check if trained debiasing model exists
        debiasing_model_path = "./trained_debiasing_model"
        
        if os.path.exists(debiasing_model_path):
            print(f"✅ Loading trained debiasing model from {debiasing_model_path}")
            self.tokenizer = AutoTokenizer.from_pretrained(debiasing_model_path)
            self.model = AutoModelForSeq2SeqLM.from_pretrained(debiasing_model_path)
        else:
            print("⚠️  No trained debiasing model found!")
            print("   Please run: python train_debiasing.py")
            print("   Loading base BART model as fallback...")
            self.tokenizer = AutoTokenizer.from_pretrained("facebook/bart-large-cnn")
            self.model = AutoModelForSeq2SeqLM.from_pretrained("facebook/bart-large-cnn")
        
        self.model.to(self.device)
        self.model.eval()
        
        print("✅ FinalBiasMitigator ready!\n")
    
    def generate_unbiased_summary(
        self, 
        text: str, 
        bias_score: float,
        max_length=None,
        min_length=None
    ) -> str:
        """
        Generate unbiased version of the text
        """
        # Determine length
        input_words = len(text.split())
        if max_length is None:
            max_length = min(300, max(80, input_words // 2))
        if min_length is None:
            min_length = min(50, max_length // 3)
        
        print(f"   📏 Target: {min_length}-{max_length} words")
        print(f"   🛡️ Bias score: {bias_score:.1%}")
        
        # Tokenize
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            max_length=512,
            truncation=True,
            padding=True
        ).to(self.device)
        
        # Generate
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_length=max_length,
                min_length=min_length,
                num_beams=5,
                length_penalty=1.2,
                early_stopping=True,
                no_repeat_ngram_size=3,
                temperature=0.8,
                do_sample=False
            )
        
        # Decode
        summary = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Post-process
        summary = self._post_process(summary)
        
        print(f"   ✅ Generated: {len(summary.split())} words")
        
        return summary
    
    def _post_process(self, text: str) -> str:
        """Final cleanup"""
        import re
        
        # Remove any remaining problematic phrases
        problematic = [
            'too emotional', 'naturally more', 'inherently',
            'supposedly', 'tend to be', 'typically are'
        ]
        
        for phrase in problematic:
            text = re.sub(rf'\b{phrase}\b', '', text, flags=re.IGNORECASE)
        
        # Clean up spacing
        text = re.sub(r'\s+', ' ', text).strip()
        
        # Ensure proper capitalization
        if text and not text[0].isupper():
            text = text[0].upper() + text[1:]
        
        # Ensure ends with period
        if text and not text.endswith(('.', '!', '?')):
            text += '.'
        
        return text
    
    def save_model(self, path: str):
        """Save model"""
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)
        print(f"💾 Model saved to {path}")
    
    def load_model(self, path: str):
        """Load model"""
        self.model = AutoModelForSeq2SeqLM.from_pretrained(path).to(self.device)
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        self.model.eval()
        print(f"📂 Model loaded from {path}")