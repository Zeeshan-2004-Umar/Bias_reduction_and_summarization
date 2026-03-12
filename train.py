"""
Training script for bias mitigation model
"""

import torch
from models import BiasDetector, BiasMitigator
from utils import create_sample_training_data
import config
import os


def main():
    print("="*60)
    print("🚀 BIAS MITIGATION MODEL TRAINING")
    print("="*60)
    
    # Check GPU availability
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\n💻 Using device: {device}")
    if device == "cuda":
        print(f"   GPU: {torch.cuda.get_device_name(0)}")
        print(f"   Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    
    # Initialize models
    print("\n" + "="*60)
    print("STEP 1: INITIALIZING MODELS")
    print("="*60)
    
    detector = BiasDetector(device=device)
    mitigator = BiasMitigator(device=device)
    
    # Prepare training data
    print("\n" + "="*60)
    print("STEP 2: PREPARING TRAINING DATA")
    print("="*60)
    
    texts, summaries, bias_scores = create_sample_training_data()
    print(f"📊 Training samples: {len(texts)}")
    print(f"📊 Average bias score: {sum(bias_scores)/len(bias_scores):.2f}")
    
    # Augment data for high-bias samples
    print("\n🔄 Augmenting high-bias samples...")
    augmented_texts = []
    augmented_summaries = []
    augmented_scores = []
    
    for text, summary, score in zip(texts, summaries, bias_scores):
        # Add original
        augmented_texts.append(text)
        augmented_summaries.append(summary)
        augmented_scores.append(score)
        
        # Add augmented versions if high bias
        if score > config.BIAS_THRESHOLD:
            aug_versions = mitigator.augment_data(text, score)
            for aug_text in aug_versions[1:]:  # Skip original
                augmented_texts.append(aug_text)
                augmented_summaries.append(summary)
                augmented_scores.append(score)
    
    print(f"✅ Total samples after augmentation: {len(augmented_texts)}")
    
    # Train the model
    print("\n" + "="*60)
    print("STEP 3: TRAINING WITH BIAS MITIGATION")
    print("="*60)
    
    mitigator.train(
        augmented_texts,
        augmented_summaries,
        augmented_scores,
        epochs=config.TRAINING_CONFIG["num_epochs"]
    )
    
    # Save the model
    print("\n" + "="*60)
    print("STEP 4: SAVING MODEL")
    print("="*60)
    
    model_dir = "./trained_model"
    os.makedirs(model_dir, exist_ok=True)
    mitigator.save_model(model_dir)
    
    print("\n" + "="*60)
    print("✅ TRAINING COMPLETED SUCCESSFULLY!")
    print("="*60)
    print(f"\n📁 Model saved to: {model_dir}")
    print("🎯 You can now use inference.py or app.py to test the model")


if __name__ == "__main__":
    main()