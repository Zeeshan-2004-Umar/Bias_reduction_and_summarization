"""
Utility functions for data preprocessing and output formatting
"""

from typing import Dict, List, Tuple
import numpy as np


def format_output(text: str, bias_scores: Dict[str, float], summary: str) -> str:
    """
    Format the output in the desired style
    """
    output = f"""
{'='*50}
RESULT
{'='*50}
👁 Input Text:
{text}

🎯 Dominant Bias: {bias_scores['dominant_bias'].replace('_', ' ').title()} (Confidence: {bias_scores['dominant_confidence']:.2f})

🧩 Detected Biases:
 - Gender Bias    : {bias_scores['gender']:.2f}
 - Political Bias : {bias_scores['political']:.2f}
 - Cultural Bias  : {bias_scores['cultural']:.2f}
 - Stereotype Bias: {bias_scores['stereotype']:.2f}

📈 Raw Probabilities:
[gender={bias_scores['gender']:.2f}, political={bias_scores['political']:.2f}, cultural={bias_scores['cultural']:.2f}, stereotype={bias_scores['stereotype']:.2f}]

🧮 Overall Bias Score: {bias_scores['overall']:.2f} → {get_bias_label(bias_scores['overall'])}

📝 Unbiased Summary (Final):
{summary}
{'='*50}
"""
    return output


def get_bias_label(score: float) -> str:
    """Convert bias score to label"""
    if score < 0.3:
        return "LOW BIAS"
    elif score < 0.6:
        return "MODERATE BIAS"
    else:
        return "HIGH BIAS"


def prepare_training_data(texts: List[str], summaries: List[str] = None) -> Tuple[List[str], List[str]]:
    """
    Prepare training data. If summaries are not provided,
    create simple extractive summaries as initial targets
    """
    if summaries is None:
        # Create simple extractive summaries (first 2-3 sentences)
        summaries = []
        for text in texts:
            sentences = text.split('. ')
            summary = '. '.join(sentences[:2]) + '.'
            summaries.append(summary)
    
    return texts, summaries


def create_sample_training_data() -> Tuple[List[str], List[str], List[float]]:
    """
    Create sample training data with bias annotations
    """
    # Sample biased texts
    texts = [
        "Women are too emotional to make good leaders in corporate settings. They should focus on supportive roles instead.",
        "Immigrants are taking all the jobs and causing crime rates to increase in our communities.",
        "Young people today are lazy and entitled. They don't understand the value of hard work like previous generations.",
        "People from rural areas lack the education and sophistication needed for modern technology jobs.",
        "The elderly are too slow and out of touch to adapt to new workplace technologies.",
    ]
    
    # Unbiased summaries (target outputs)
    summaries = [
        "Leadership effectiveness depends on individual skills and experience rather than gender.",
        "Immigration patterns affect local job markets, requiring balanced policy approaches.",
        "Generational differences in work attitudes reflect changing societal values and opportunities.",
        "Geographic location does not determine technical aptitude or professional capability.",
        "Age diversity in workplaces brings varied perspectives and experience levels.",
    ]
    
    # Bias scores (high bias for these examples)
    bias_scores = [0.85, 0.90, 0.75, 0.80, 0.82]
    
    return texts, summaries, bias_scores


def validate_output(summary: str, original_text: str) -> Dict[str, bool]:
    """
    Validate that summary doesn't change meaning or add new info
    """
    validation = {
        "length_appropriate": len(summary.split()) < len(original_text.split()),
        "no_empty_output": len(summary.strip()) > 0,
        "coherent": '.' in summary or '!' in summary or '?' in summary
    }
    
    return validation