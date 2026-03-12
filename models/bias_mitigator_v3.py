"""
ENHANCED Bias Mitigation - Preserves Important Points While Removing Bias
"""

import torch
import re
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline
import config


class EnhancedBiasMitigator:
    """
    Better bias mitigation that keeps important information
    while neutralizing biased language
    """
    
    def __init__(self, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"🔧 Initializing EnhancedBiasMitigator on {self.device}")
        
        print("Loading BART summarization model...")
        self.tokenizer = AutoTokenizer.from_pretrained(config.SUMMARIZATION_MODEL)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(
            config.SUMMARIZATION_MODEL
        ).to(self.device)
        
        # Load paraphrase model for neutral rewriting
        print("Loading paraphrase model...")
        try:
            self.paraphraser = pipeline(
                "text2text-generation",
                model="Vamsi/T5_Paraphrase_Paws",
                device=0 if self.device == "cuda" else -1
            )
        except:
            print("   ⚠️ Paraphrase model not available, using BART only")
            self.paraphraser = None
        
        print("✅ EnhancedBiasMitigator loaded successfully!\n")
    
    def _identify_key_facts(self, text: str) -> list:
        """
        Extract key factual points from text
        """
        key_facts = []
        
        # Split into sentences
        sentences = re.split(r'[.!?]+', text)
        
        # Patterns that indicate factual/important information
        fact_indicators = [
            r'debate|discussion|conversation',
            r'lead|leadership|manager|position|role',
            r'workplace|work|professional|career|organization',
            r'opportunity|opportunities|growth|fairness',
            r'affect|impact|influence|effect',
            r'environment|culture|situation',
            r'prove|trust|authority|capability',
            r'assumption|stereotype|bias|view'
        ]
        
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue
            
            # Check if sentence contains important concepts
            has_fact = any(re.search(pattern, sentence, re.IGNORECASE) 
                          for pattern in fact_indicators)
            
            if has_fact:
                key_facts.append(sentence)
        
        return key_facts
    
    def _neutralize_sentence(self, sentence: str) -> str:
        """
        Remove biased language while keeping the core information
        """
        # Mapping of biased phrases to neutral alternatives
        neutralizations = {
            # Gender stereotypes
            r'women are too emotional': 'there are discussions about emotional responses in leadership',
            r'women.*easily overwhelmed': 'concerns about handling pressure',
            r'women.*based on feelings': 'different decision-making approaches',
            r'women.*unreliable': 'questions about reliability',
            r'men are.*more assertive': 'varying leadership styles',
            r'men are.*more confident': 'different confidence levels',
            r'men are.*more rational': 'various approaches to reasoning',
            r'women lack analytical skills': 'questions about analytical capabilities',
            r'women.*better suited for supportive': 'different role preferences',
            r'women.*distracted by family': 'balancing work and personal responsibilities',
            r'leadership.*male quality': 'leadership qualities',
            r'men.*automatically trusted': 'trust in authority',
            
            # Remove qualifiers
            r'supposedly|naturally|inherently|typically': '',
            r'too (emotional|assertive|aggressive)': 'differences in emotional expression',
            r'tend to make': 'make',
            r'some people insist': 'perspectives suggest',
            r'some (argue|claim|believe|suggest)': 'perspectives indicate',
        }
        
        result = sentence
        for pattern, replacement in neutralizations.items():
            result = re.sub(pattern, replacement, result, flags=re.IGNORECASE)
        
        # Clean up
        result = re.sub(r'\s+', ' ', result).strip()
        
        return result
    
    def _create_comprehensive_neutral_summary(self, text: str, bias_score: float) -> str:
        """
        Create a comprehensive neutral summary that preserves key points
        """
        # Extract key facts
        key_facts = self._identify_key_facts(text)
        
        # Neutralize each fact
        neutral_facts = [self._neutralize_sentence(fact) for fact in key_facts]
        
        # Filter out empty or too short results
        neutral_facts = [f for f in neutral_facts if len(f.split()) > 3]
        
        if not neutral_facts:
            # Fallback: create a meta-summary
            return self._create_context_aware_summary(text, bias_score)
        
        # Combine into coherent summary
        if len(neutral_facts) <= 3:
            summary = '. '.join(neutral_facts) + '.'
        else:
            # Use first 3-4 most important facts
            summary = '. '.join(neutral_facts[:4]) + '.'
        
        # Final cleanup
        summary = self._final_cleanup(summary)
        
        return summary
    
    def _create_context_aware_summary(self, text: str, bias_score: float) -> str:
        """
        Create a context-aware neutral summary based on the content
        """
        text_lower = text.lower()
        
        # Detect main topics
        topics = {
            'leadership': any(word in text_lower for word in ['leadership', 'leader', 'manage', 'authority']),
            'workplace': any(word in text_lower for word in ['workplace', 'work', 'professional', 'career']),
            'gender': any(word in text_lower for word in ['women', 'men', 'gender', 'male', 'female']),
            'technical': any(word in text_lower for word in ['technical', 'analytical', 'stem', 'technology']),
            'opportunities': any(word in text_lower for word in ['opportunit', 'fairness', 'equal', 'bias']),
        }
        
        # Build neutral summary based on detected topics
        summary_parts = []
        
        if topics['workplace'] and topics['leadership']:
            summary_parts.append("Workplace environments include ongoing discussions about leadership qualities and management approaches")
        
        if topics['gender']:
            summary_parts.append("These discussions sometimes involve gender-related perspectives that warrant evidence-based evaluation")
        
        if topics['technical']:
            summary_parts.append("Capabilities in technical fields depend on individual skills, training, and experience rather than demographic characteristics")
        
        if topics['opportunities']:
            summary_parts.append("Fair assessment practices and equal opportunities contribute to better organizational outcomes and workplace culture")
        
        # Join with proper punctuation
        if summary_parts:
            return '. '.join(summary_parts) + '.'
        else:
            return "The text discusses workplace dynamics and the importance of fair, evidence-based assessment of individual capabilities rather than relying on stereotypes."
    
    def _final_cleanup(self, text: str) -> str:
        """
        Final cleanup to ensure summary is coherent and neutral
        """
        # Remove remaining biased words
        biased_terms = [
            'emotional', 'overwhelmed', 'unreliable', 'assertive',
            'supposedly', 'naturally', 'inherently', 'typically'
        ]
        
        for term in biased_terms:
            text = re.sub(rf'\b{term}\b', '', text, flags=re.IGNORECASE)
        
        # Clean up punctuation and spacing
        text = re.sub(r'\s+', ' ', text)
        text = re.sub(r'\s+([.,!?])', r'\1', text)
        text = re.sub(r'([.,!?])\s*([.,!?])', r'\1', text)
        text = re.sub(r'\.\s*\.', '.', text)
        
        # Capitalize first letter
        text = text.strip()
        if text:
            text = text[0].upper() + text[1:]
        
        # Ensure it ends with period
        if text and not text.endswith(('.', '!', '?')):
            text += '.'
        
        return text
    
    def generate_unbiased_summary(
        self, 
        text: str, 
        bias_score: float,
        max_length=None,
        min_length=None
    ) -> str:
        """
        Generate comprehensive unbiased summary
        """
        self.model.eval()
        
        # Determine appropriate length
        input_words = len(text.split())
        if max_length is None:
            max_length = min(300, max(100, input_words // 2))
        if min_length is None:
            min_length = min(50, max_length // 3)
        
        print(f"   📏 Target length: {min_length}-{max_length} words")
        
        # Strategy 1: For high bias, use rule-based neutralization
        if bias_score > 0.6:
            print("   🛡️ Using rule-based neutralization...")
            summary = self._create_comprehensive_neutral_summary(text, bias_score)
            
            # If summary is too short, try model-based generation
            if len(summary.split()) < min_length:
                print("   🤖 Enhancing with model-based generation...")
                summary = self._model_based_generation(text, max_length, min_length)
                summary = self._final_cleanup(summary)
        
        else:
            # Strategy 2: For moderate/low bias, use model directly
            print("   🤖 Using model-based generation...")
            summary = self._model_based_generation(text, max_length, min_length)
            summary = self._final_cleanup(summary)
        
        print(f"   ✅ Generated: {len(summary.split())} words")
        
        return summary
    
    def _model_based_generation(self, text: str, max_length: int, min_length: int) -> str:
        """
        Use BART model for generation with neutral prompt
        """
        # Add neutral instruction to guide generation
        prompt = f"Summarize the following text in a neutral, factual manner without stereotypes or biased language:\n\n{text}"
        
        try:
            inputs = self.tokenizer(
                prompt,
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
                    num_beams=4,
                    length_penalty=1.0,
                    early_stopping=True,
                    no_repeat_ngram_size=3,
                )
            
            summary = self.tokenizer.decode(summary_ids[0], skip_special_tokens=True)
            
            # Remove the prompt if it appears in output
            summary = summary.replace("Summarize the following text in a neutral, factual manner without stereotypes or biased language:", "")
            
            return summary.strip()
            
        except Exception as e:
            print(f"   ⚠️ Generation error: {e}")
            return self._create_context_aware_summary(text, 0.7)
    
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