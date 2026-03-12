"""
Test Enhanced Bias Mitigation - Better summaries with important points
"""

import torch
from models import BiasDetector
from models.bias_mitigator_v3 import EnhancedBiasMitigator
from utils import format_output

# Paste your text here
TEXT = """
Many workplaces continue to debate whether men or women are better suited for leadership, and biased opinions often influence these discussions. Some employees argue that women are too emotional and easily overwhelmed, claiming they tend to make decisions based on feelings rather than logic. They believe this makes women unreliable in high-pressure situations, especially in roles that require tough decision-making. On the other hand, men are frequently described as naturally more assertive, confident, and rational, with some people insisting that these traits make them better managers and more capable leaders. There are also comments suggesting that women struggle with technical fields because they supposedly lack analytical skills, and that they are better suited for supportive or administrative tasks instead of strategic positions. Additionally, some argue that women become distracted by family responsibilities, making them less committed to demanding careers. These biased assumptions continue to circulate in workplace conversations, reinforcing the idea that leadership is inherently a male quality. Such views create an environment where women constantly have to prove themselves, while men are automatically trusted with authority. This ongoing bias leads to unequal opportunities and negatively affects professional growth, workplace culture, and overall organizational fairness.
"""

def main():
    print("="*70)
    print("🔬 ENHANCED BIAS MITIGATION TEST")
    print("="*70)
    
    word_count = len(TEXT.split())
    print(f"\n📊 Input: {word_count} words, {len(TEXT)} characters")
    
    # Initialize
    print("\n🔧 Loading models...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    detector = BiasDetector(device=device)
    mitigator = EnhancedBiasMitigator(device=device)
    
    # Detect bias
    print("\n" + "="*70)
    print("STEP 1: BIAS DETECTION")
    print("="*70)
    bias_scores = detector.detect_all_biases(TEXT)
    
    print(f"\n🎯 Detected Biases:")
    print(f"   Gender:     {bias_scores['gender']:.1%}")
    print(f"   Political:  {bias_scores['political']:.1%}")
    print(f"   Cultural:   {bias_scores['cultural']:.1%}")
    print(f"   Stereotype: {bias_scores['stereotype']:.1%}")
    print(f"   Overall:    {bias_scores['overall']:.1%} - {detector.get_bias_label(bias_scores['overall'])}")
    
    # Mitigate
    print("\n" + "="*70)
    print("STEP 2 & 3: ENHANCED BIAS MITIGATION")
    print("="*70)
    
    summary = mitigator.generate_unbiased_summary(
        TEXT,
        bias_scores['overall'],
        max_length=150,
        min_length=60
    )
    
    # Results
    print("\n" + "="*70)
    print("FINAL RESULT")
    print("="*70)
    
    result = format_output(TEXT, bias_scores, summary)
    print(result)
    
    # Analysis
    print("\n" + "="*70)
    print("📊 SUMMARY ANALYSIS")
    print("="*70)
    print(f"Input words:      {word_count}")
    print(f"Summary words:    {len(summary.split())}")
    print(f"Compression:      {(1 - len(summary.split())/word_count)*100:.1f}%")
    print(f"\n✨ Summary should now preserve important points while removing bias!")

if __name__ == "__main__":
    main()