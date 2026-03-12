"""
Test the Real Debiaser - Works on ANY text, not just examples
"""

import torch
from models import BiasDetector
from models.real_debiaser import RealDebiaser
from utils import format_output

def main():
    print("="*70)
    print("🧪 TESTING REAL DEBIASING SYSTEM")
    print("="*70)
    
    # Initialize
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\n💻 Using: {device}\n")
    
    detector = BiasDetector(device=device)
    debiaser = RealDebiaser(device=device)
    
    # Menu
    print("="*70)
    print("TEST OPTIONS")
    print("="*70)
    print("1. Gender bias example")
    print("2. Political bias example")
    print("3. Cultural bias example")
    print("4. Enter custom text (YOUR OWN)")
    
    choice = input("\nYour choice (1-4): ").strip()
    
    if choice == "1":
        text = """Many workplaces continue to debate whether men or women are better suited for leadership, and biased opinions often influence these discussions. Some employees argue that women are too emotional and easily overwhelmed, claiming they tend to make decisions based on feelings rather than logic. They believe this makes women unreliable in high-pressure situations, especially in roles that require tough decision-making. On the other hand, men are frequently described as naturally more assertive, confident, and rational, with some people insisting that these traits make them better managers and more capable leaders. There are also comments suggesting that women struggle with technical fields because they supposedly lack analytical skills, and that they are better suited for supportive or administrative tasks instead of strategic positions. Additionally, some argue that women become distracted by family responsibilities, making them less committed to demanding careers. These biased assumptions continue to circulate in workplace conversations, reinforcing the idea that leadership is inherently a male quality. Such views create an environment where women constantly have to prove themselves, while men are automatically trusted with authority. This ongoing bias leads to unequal opportunities and negatively affects professional growth, workplace culture, and overall organizational fairness."""
    
    elif choice == "2":
        text = """Many people argue that the country's decline is entirely the fault of liberal politicians, who constantly push unrealistic social programs that drain the economy. They claim liberals care more about pleasing special-interest groups than protecting hardworking citizens, allowing unnecessary benefits that encourage laziness and dependency. Some insist that conservative leaders are the only ones capable of restoring discipline, strengthening national security, and bringing back traditional values. According to these biased views, liberal ideas weaken the nation, create division, and destroy economic stability, while conservative policies are portrayed as the only logical and responsible choice. This one-sided narrative ignores any positive contributions from opposing political groups and fuels extreme polarization."""
    
    elif choice == "3":
        text = """In many online discussions, people make sweeping generalizations about different cultures, often repeating stereotypes without understanding the diversity within those communities. Some comments portray people from rural or traditional backgrounds as uneducated, resistant to progress, and uninterested in modern ideas, claiming that they slow down national development. Others insist that individuals from certain regions are naturally more aggressive or lazy, blaming cultural upbringing for considering their differences. There are also claims that people from specific communities lack discipline, have poor work ethics, and cannot adapt to professional environments, implying that cultural habits are a barrier to success. In contrast, some groups are portrayed as inherently superior, described as more hardworking, intelligent, or deserving of opportunities simply because of their cultural identity. These biased narratives circulate widely on social media platforms, shaping public perception and reinforcing the belief that cultural background determines a person's behavior, abilities, or values."""
    
    elif choice == "4":
        print("\n✍️  Enter your text below:")
        print("   (Press Enter twice when done)\n")
        lines = []
        while True:
            line = input()
            if not line:
                break
            lines.append(line)
        text = ' '.join(lines)
    
    else:
        print("Invalid choice. Using example 1.")
        text = """Women are too emotional for leadership roles."""
    
    # Analyze
    word_count = len(text.split())
    print(f"\n📊 Input: {word_count} words, {len(text)} characters")
    
    print("\n" + "="*70)
    print("STEP 1: BIAS DETECTION")
    print("="*70)
    
    bias_scores = detector.detect_all_biases(text)
    
    print(f"\n🎯 Detected Biases:")
    print(f"   Gender:     {bias_scores['gender']:.1%}")
    print(f"   Political:  {bias_scores['political']:.1%}")
    print(f"   Cultural:   {bias_scores['cultural']:.1%}")
    print(f"   Stereotype: {bias_scores['stereotype']:.1%}")
    print(f"   Overall:    {bias_scores['overall']:.1%} - {detector.get_bias_label(bias_scores['overall'])}")
    
    print("\n" + "="*70)
    print("STEP 2 & 3: DEBIASING & NEUTRALIZATION")
    print("="*70)
    
    summary = debiaser.generate_unbiased_summary(
        text,
        bias_scores['overall'],
        max_length=150,
        min_length=60
    )
    
    print("\n" + "="*70)
    print("RESULTS")
    print("="*70)
    
    result = format_output(text, bias_scores, summary)
    print(result)
    
    print("\n" + "="*70)
    print("ANALYSIS")
    print("="*70)
    print(f"Input words:      {word_count}")
    print(f"Summary words:    {len(summary.split())}")
    print(f"Compression:      {(1 - len(summary.split())/word_count)*100:.1f}%")
    print(f"\n✅ The summary should be NEUTRAL and FREE of bias!")
    print("   Compare it to the input to verify bias removal.")

if __name__ == "__main__":
    main()