"""
Inference script for testing the bias mitigation model
"""

import torch
from models import BiasDetector, BiasMitigator
from utils import format_output, validate_output
import config
import sys


def run_inference(text: str, model_path=None):
    """
    Run complete bias detection and mitigation pipeline
    """
    # Check GPU
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"💻 Using device: {device}\n")
    
    # Initialize models
    print("🔧 Loading models...")
    detector = BiasDetector(device=device)
    mitigator = BiasMitigator(device=device)
    
    # Load trained model if available
    if model_path:
        try:
            mitigator.load_model(model_path)
        except Exception as e:
            print(f"⚠️  Could not load custom model: {e}")
            print("   Using base BART model instead.\n")
    
    # Step 1: Detect bias
    print("="*60)
    print("STEP 1: BIAS DETECTION")
    print("="*60)
    bias_scores = detector.detect_all_biases(text)
    
    print(f"\n🎯 Detected Biases:")
    print(f"   Gender: {bias_scores['gender']:.3f}")
    print(f"   Political: {bias_scores['political']:.3f}")
    print(f"   Stereotype: {bias_scores['stereotype']:.3f}")
    print(f"   Cultural: {bias_scores['cultural']:.3f}")
    print(f"   Overall: {bias_scores['overall']:.3f}")
    print(f"   Label: {detector.get_bias_label(bias_scores['overall'])}")
    
    # Step 2 & 3: Mitigate bias
    print("\n" + "="*60)
    print("STEP 2 & 3: BIAS MITIGATION & POST-PROCESSING")
    print("="*60)
    
    if bias_scores['overall'] > config.BIAS_THRESHOLD:
        print("⚠️  High bias detected! Applying mitigation strategies...")
        print("   - Data augmentation")
        print("   - Fairness-aware generation")
        print("   - Post-processing filters")
    else:
        print("✅ Low bias detected. Generating standard summary...")
    
    summary = mitigator.generate_unbiased_summary(
        text,
        bias_scores['overall']
    )
    
    # Validate output
    validation = validate_output(summary, text)
    print(f"\n📋 Output Validation:")
    print(f"   Length appropriate: {validation['length_appropriate']}")
    print(f"   Non-empty: {validation['no_empty_output']}")
    print(f"   Coherent: {validation['coherent']}")
    
    # Format and display result
    print("\n" + "="*60)
    print("FINAL RESULT")
    print("="*60)
    result = format_output(text, bias_scores, summary)
    print(result)
    
    return summary, bias_scores


def main():
    # Example test cases
    test_texts = {
        "1": """In recent discussions, some people claimed that immigrants cause economic problems and that young people today are too irresponsible to contribute meaningfully to society. A few comments even suggested that women are too emotional to make good leaders and that rural communities lack the intelligence needed for technological growth. These statements have been spreading online, creating a lot of unnecessary tension.""",
        
        "2": """The new policy has been criticized by conservative groups who argue it undermines traditional values. Liberal activists, however, celebrate it as progress. Some commentators suggest that people from certain regions are naturally more suited to these changes than others.""",
        
        "3": """Women in tech face unique challenges. Studies show they are often overlooked for promotions. Some argue this is due to biological differences in technical aptitude, while others point to systemic biases in hiring and advancement."""
    }
    
    print("="*60)
    print("🔬 BIAS MITIGATION INFERENCE")
    print("="*60)
    print("\nAvailable test cases:")
    for key, text in test_texts.items():
        print(f"  [{key}] {text[:80]}...")
    print("  [custom] Enter your own text")
    
    choice = input("\nSelect test case (1-3 or 'custom'): ").strip()
    
    if choice in test_texts:
        text = test_texts[choice]
    elif choice.lower() == 'custom':
        print("\nEnter your text (press Enter twice to finish):")
        lines = []
        while True:
            line = input()
            if line:
                lines.append(line)
            else:
                break
        text = ' '.join(lines)
    else:
        print("Invalid choice. Using test case 1.")
        text = test_texts["1"]
    
    # Check for trained model
    model_path = "./trained_model"
    import os
    if not os.path.exists(model_path):
        print("\n⚠️  No trained model found. Using base BART model.")
        print("   Run train.py first for better results.\n")
        model_path = None
    
    # Run inference
    run_inference(text, model_path)


if __name__ == "__main__":
    main()