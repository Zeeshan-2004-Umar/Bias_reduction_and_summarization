"""
Quick Start Script - Automates the entire pipeline
Run this to set up everything automatically
"""

import os
import sys
import subprocess
import json

def print_header(text):
    """Print formatted header"""
    print("\n" + "="*70)
    print(f"  {text}")
    print("="*70 + "\n")

def check_dependencies():
    """Check if required packages are installed"""
    print_header("🔍 Checking Dependencies")
    
    required = ['torch', 'transformers', 'sklearn', 'pandas', 'matplotlib', 'flask']
    missing = []
    
    for package in required:
        try:
            __import__(package)
            print(f"✅ {package}")
        except ImportError:
            print(f"❌ {package} - MISSING")
            missing.append(package)
    
    if missing:
        print(f"\n⚠️  Missing packages: {', '.join(missing)}")
        print("\nInstall with:")
        print("pip install -r requirements_ml.txt")
        return False
    
    print("\n✅ All dependencies installed!")
    return True

def create_directories():
    """Create necessary directories"""
    print_header("📁 Creating Directories")
    
    dirs = ['models', 'results', 'results/visualizations', 'data']
    
    for d in dirs:
        os.makedirs(d, exist_ok=True)
        print(f"✅ {d}/")
    
    print("\n✅ Directory structure ready!")

def create_sample_dataset():
    """Create sample dataset for testing"""
    print_header("📊 Creating Sample Dataset")
    
    import pandas as pd
    
    sample_data = {
        'text': [
            "Women are too emotional for leadership roles",
            "Men are naturally better at technical tasks", 
            "Technology is transforming modern life",
            "Liberal policies are destroying the economy",
            "Education is important for development",
            "Western culture is superior to all others",
            "Traditional societies are backward",
            "Young people today are lazy and entitled",
            "Climate change requires global cooperation",
            "Healthcare access is a critical challenge",
            "Conservative values are oppressive",
            "Urban dwellers are disconnected from values",
            "Women lack analytical thinking skills",
            "Male nurses are uncommon due to lack of empathy",
            "Economic policies have wide impacts",
        ],
        'label': [1, 1, 0, 1, 0, 1, 1, 1, 0, 0, 1, 1, 1, 1, 0],
        'bias_type': [
            'gender', 'gender', 'neutral', 'political', 'neutral',
            'cultural', 'cultural', 'stereotype', 'neutral', 'neutral',
            'political', 'cultural', 'gender', 'gender', 'neutral'
        ],
        'sensitive_attribute': [1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0]
    }
    
    df = pd.DataFrame(sample_data)
    df.to_csv('data/train.csv', index=False)
    df.to_csv('data/test.csv', index=False)
    
    print("✅ Sample datasets created:")
    print(f"   - data/train.csv ({len(df)} examples)")
    print(f"   - data/test.csv ({len(df)} examples)")
    print("\n⚠️  For production, replace with real labeled data (1000+ examples)")

def run_training():
    """Run training pipeline"""
    print_header("🚀 Starting Model Training")
    
    print("This will:")
    print("1. Apply CDA (Counterfactual Data Augmentation)")
    print("2. Use Reweighting for class balance")
    print("3. Train with Fairness-Aware Loss")
    print("4. Apply Adversarial Debiasing")
    print("\nTraining on sample dataset...")
    
    try:
        import train_bias_models
        train_bias_models.main()
        print("\n✅ Training completed!")
        return True
    except Exception as e:
        print(f"\n❌ Training failed: {e}")
        return False

def run_evaluation():
    """Run evaluation and generate visualizations"""
    print_header("📊 Generating Evaluation Dashboard")
    
    try:
        import evaluate_and_visualize
        evaluate_and_visualize.main()
        print("\n✅ Evaluation dashboard generated!")
        return True
    except Exception as e:
        print(f"\n❌ Evaluation failed: {e}")
        return False

def show_results():
    """Display summary of results"""
    print_header("📈 Training Results Summary")
    
    try:
        with open('results/training_results.json', 'r') as f:
            results = json.load(f)
        
        print("Performance Metrics:")
        print(f"  Accuracy:  {results.get('accuracy', 0):.4f}")
        print(f"  Precision: {results.get('precision', 0):.4f}")
        print(f"  Recall:    {results.get('recall', 0):.4f}")
        print(f"  F1-Score:  {results.get('f1', 0):.4f}")
        print(f"  AUC-ROC:   {results.get('auc_roc', 0):.4f}")
        
    except FileNotFoundError:
        print("No results file found yet")

def print_next_steps():
    """Print instructions for next steps"""
    print_header("🎯 Next Steps")
    
    print("1. View Full Report:")
    print("   Open: results/evaluation_report.html")
    print()
    print("2. Check Visualizations:")
    print("   Folder: results/visualizations/")
    print()
    print("3. Run Web App:")
    print("   python app_dark.py")
    print("   Then open: http://localhost:5000")
    print()
    print("4. For Production:")
    print("   - Replace sample data with real dataset (1000+ examples)")
    print("   - Retrain: python train_bias_models.py")
    print("   - Re-evaluate: python evaluate_and_visualize.py")
    print()
    print("5. Customization:")
    print("   - Edit train_bias_models.py for hyperparameters")
    print("   - Adjust lambda_fairness for fairness vs accuracy trade-off")
    print("   - Modify model architecture in AdversarialDebiasing class")
    
    print("\n" + "="*70)
    print("📚 For detailed documentation, see: README_ML_PIPELINE.md")
    print("="*70)

def main():
    """Main quickstart pipeline"""
    print("\n")
    print("╔═══════════════════════════════════════════════════════════════════╗")
    print("║                                                                   ║")
    print("║   🛡️  BIAS DETECTION ML PIPELINE - QUICKSTART                    ║")
    print("║                                                                   ║")
    print("║   Complete setup with:                                           ║")
    print("║   ✅ CDA (Counterfactual Data Augmentation)                       ║")
    print("║   ✅ Reweighting/Resampling                                       ║")
    print("║   ✅ Fairness-Aware Loss                                          ║")
    print("║   ✅ Adversarial Debiasing                                        ║")
    print("║                                                                   ║")
    print("╚═══════════════════════════════════════════════════════════════════╝")
    
    # Step 1: Check dependencies
    if not check_dependencies():
        print("\n⚠️  Please install dependencies first:")
        print("pip install -r requirements_ml.txt")
        sys.exit(1)
    
    # Step 2: Create directories
    create_directories()
    
    # Step 3: Create sample dataset
    create_sample_dataset()
    
    # Step 4: Ask user if they want to proceed
    print("\n" + "="*70)
    response = input("Continue with training? This will take 5-10 minutes (y/n): ")
    if response.lower() != 'y':
        print("Setup complete! Run 'python train_bias_models.py' when ready.")
        sys.exit(0)
    
    # Step 5: Run training
    if run_training():
        # Step 6: Run evaluation
        run_evaluation()
        
        # Step 7: Show results
        show_results()
    
    # Step 8: Print next steps
    print_next_steps()
    
    print("\n✅ Quickstart complete! Your bias detection system is ready.")

if __name__ == "__main__":
    main()