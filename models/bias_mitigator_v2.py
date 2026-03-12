"""
IMPROVED Bias Mitigation Module with stronger debiasing
"""

import torch
import torch.nn as nn
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    pipeline
)
import numpy as np
from typing import List, Dict
import config
import re


class ImprovedBiasMitigator:
    """
    Enhanced bias mitigation with stronger post-processing
    and better debiasing strategies
    """
    
    def __init__(self, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"🔧 Initializing ImprovedBiasMitigator on {self.device}")
        
        # Load BART model for summarization
        print("Loading BART summarization model...")
        self.tokenizer = AutoTokenizer.from_pretrained(config.SUMMARIZATION_MODEL)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(
            config.SUMMARIZATION_MODEL
        ).to(self.device)
        
        # Biased terms to remove/neutralize
        self.bias_patterns = self._load_bias_patterns()
        
        print("✅ ImprovedBiasMitigator loaded successfully!\n")
    
    def _load_bias_patterns(self):
        """Load patterns of biased language to detect and remove"""
        return {
            'gender_stereotypes': [
                r'\b(too emotional|easily overwhelmed|based on feelings|unreliable)\b',
                r'\b(naturally more assertive|naturally more confident|inherently)\b',
                r'\b(lack analytical skills|better suited for supportive)\b',
                r'\b(distracted by family|less committed)\b',
                r'\b(women are|men are|females are|males are)\s+(too|more|less|not)',
            ],
            'generalizations': [
                r'\b(all women|all men|every woman|every man)\b',
                r'\b(women tend to|men tend to|women always|men always)\b',
                r'\b(typically|naturally|inherently|supposedly)\s+(better|worse|stronger|weaker)',
            ],
            'stereotypical_traits': [
                r'\b(emotional|irrational|aggressive|passive|submissive|dominant)\s+(women|men|gender)',
            ]
        }
    
    def _extract_factual_content(self, text: str) -> str:
        """
        Extract only factual, non-biased information from text
        This is the key improvement - remove biased opinions, keep only facts
        """
        # Split into sentences
        sentences = re.split(r'[.!?]+', text)
        factual_sentences = []
        
        # Keywords that indicate bias/opinion
        opinion_indicators = [
            'argue', 'claim', 'believe', 'insist', 'suggest', 'supposedly',
            'some people', 'some say', 'they think', 'opinions', 'described as',
            'frequently described', 'often said', 'commented', 'views'
        ]
        
        # Keywords for facts/neutral observations
        factual_indicators = [
            'studies show', 'research indicates', 'data suggests', 
            'according to', 'evidence', 'statistics', 'workplace', 'debate',
            'discussions', 'opportunities', 'affects', 'leads to'
        ]
        
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue
            
            # Check if sentence contains biased patterns
            is_biased = False
            for category, patterns in self.bias_patterns.items():
                for pattern in patterns:
                    if re.search(pattern, sentence, re.IGNORECASE):
                        is_biased = True
                        break
                if is_biased:
                    break
            
            # Check for opinion indicators
            has_opinion = any(indicator in sentence.lower() for indicator in opinion_indicators)
            
            # Keep sentence if it's factual or neutral observation
            if not is_biased and not has_opinion:
                factual_sentences.append(sentence)
            elif any(indicator in sentence.lower() for indicator in factual_indicators):
                # Even if it has opinion indicators, keep if it has factual indicators
                factual_sentences.append(sentence)
        
        return '. '.join(factual_sentences) + '.'
    
    def _create_neutral_summary(self, text: str, bias_score: float) -> str:
        """
        Create a neutral summary by focusing on the core issue without bias
        """
        # Extract factual content first
        factual_text = self._extract_factual_content(text)
        
        # If too much was removed, create a meta-summary about the bias itself
        if len(factual_text.split()) < 10:
            # Generate neutral meta-commentary
            return self._generate_meta_summary(text, bias_score)
        
        # Use the factual content for summarization
        return factual_text
    
    def _generate_meta_summary(self, text: str, bias_score: float) -> str:
        """
        Generate a neutral meta-summary when original content is too biased
        """
        # Identify the topic
        topic = "workplace leadership"
        if "technical" in text.lower() or "stem" in text.lower():
            topic = "technical fields"
        elif "political" in text.lower():
            topic = "political positions"
        
        # Determine bias type
        bias_type = "gender-based"
        if "immigrant" in text.lower() or "cultural" in text.lower():
            bias_type = "cultural"
        elif "political" in text.lower() or "conservative" in text.lower() or "liberal" in text.lower():
            bias_type = "political"
        
        # Create neutral summary
        neutral_summaries = [
            f"There are ongoing discussions about {bias_type} assumptions in {topic}. These discussions reflect differing viewpoints on qualifications and capabilities that warrant evidence-based evaluation rather than stereotypical judgments.",
            
            f"Workplace conversations about {topic} sometimes include {bias_type} perspectives. Research suggests that diverse perspectives and evidence-based assessments lead to better outcomes than relying on stereotypes.",
            
            f"Debates continue regarding {bias_type} considerations in {topic}. Fair assessment practices focus on individual capabilities, skills, and performance rather than group characteristics.",
        ]
        
        # Return appropriate neutral summary based on bias score
        if bias_score > 0.8:
            return neutral_summaries[0]
        elif bias_score > 0.6:
            return neutral_summaries[1]
        else:
            return neutral_summaries[2]
    
    def generate_unbiased_summary(
        self, 
        text: str, 
        bias_score: float,
        max_length=None,
        min_length=None
    ) -> str:
        """
        Generate truly unbiased summary with strong debiasing
        """
        self.model.eval()
        
        # For high bias, use rule-based debiasing first
        if bias_score > 0.6:
            print("   🛡️ High bias detected - applying strong debiasing...")
            processed_text = self._create_neutral_summary(text, bias_score)
            
            # If processed text is too short, return directly
            if len(processed_text.split()) < 30:
                return processed_text
        else:
            processed_text = text
        
        # Determine dynamic length
        input_length = len(processed_text.split())
        if max_length is None:
            max_length = min(config.MAX_SUMMARY_LENGTH, max(50, input_length // 3))
        if min_length is None:
            min_length = min(config.MIN_SUMMARY_LENGTH, max_length // 3)
        
        # Generate with BART
        try:
            inputs = self.tokenizer(
                processed_text,
                max_length=1024,
                truncation=True,
                return_tensors="pt"
            ).to(self.device)
            
            with torch.no_grad():
                summary_ids = self.model.generate(
                    inputs["input_ids"],
                    attention_mask=inputs["attention_mask"],
                    max_length=max_length,
                    min_length=min_length,
                    num_beams=6,
                    length_penalty=1.5,
                    early_stopping=True,
                    no_repeat_ngram_size=3,
                    do_sample=False
                )
            
            summary = self.tokenizer.decode(summary_ids[0], skip_special_tokens=True)
        except Exception as e:
            print(f"   ⚠️ Generation error: {e}, using processed text")
            summary = processed_text
        
        # Final post-processing
        summary = self._aggressive_post_process(summary, bias_score)
        
        return summary
    
    def _aggressive_post_process(self, summary: str, bias_score: float) -> str:
        """
        Aggressive post-processing to remove any remaining bias
        """
        # Remove biased phrases
        for category, patterns in self.bias_patterns.items():
            for pattern in patterns:
                summary = re.sub(pattern, '', summary, flags=re.IGNORECASE)
        
        # Remove specific biased words
        biased_words = [
            'emotional', 'overwhelmed', 'unreliable', 'irrational',
            'assertive', 'naturally', 'inherently', 'supposedly',
            'tend to', 'typically', 'better suited'
        ]
        
        for word in biased_words:
            summary = re.sub(rf'\b{word}\b', '', summary, flags=re.IGNORECASE)
        
        # Clean up
        summary = re.sub(r'\s+', ' ', summary).strip()
        summary = re.sub(r'\s+([.,!?])', r'\1', summary)
        
        # If summary is too damaged, return neutral statement
        if len(summary.split()) < 10:
            return self._generate_meta_summary(summary, bias_score)
        
        return summary
    
    def save_model(self, path: str):
        """Save model"""
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)
        print(f"💾 Model saved to {path}")
    
    def load_model(self, path: str):
        """Load model"""
        self.model = AutoModelForSeq2SeqLM.from_pretrained(path).to(self.device)
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        print(f"📂 Model loaded from {path}")