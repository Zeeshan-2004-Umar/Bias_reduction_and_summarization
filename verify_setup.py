"""
Verify your setup is ready for plot generation
"""

import sys
from pathlib import Path

def verify_setup():
    """Check if all required files exist"""
    print("🔍 Verifying Setup...\n")
    
    required_files = {
        'Models': [
            'models/__init__.py',
            'models/bias_detector_ml.py',
            'models/bias_detector_fixed.py',
            'models/real_debiaser.py',
        ],
        'Utils': [
            'utils/__init__.py',
            'utils/visualization.py',
        ],
        'Evaluation': [
            'evaluation/__init__.py',
            'evaluation/run_evaluation.py',
        ]
    }
    
    all_good = True
    
    for category, files in required_files.items():
        print(f"📁 {category}:")
        for file in files:
            exists = Path(file).exists()
            status = "✅" if exists else "❌"
            print(f"   {status} {file}")
            if not exists:
                all_good = False
        print()
    
    # Check imports
    print("🔧 Testing Imports:")
    
    imports_to_test = [
        ('matplotlib', 'matplotlib.pyplot'),
        ('seaborn', 'seaborn'),
        ('numpy', 'numpy'),
        ('torch', 'torch'),
        ('transformers', 'transformers'),
        ('tqdm', 'tqdm'),
    ]
    
    for display_name, module_name in imports_to_test:
        try:
            __import__(module_name)
            print(f"   ✅ {display_name}")
        except ImportError:
            print(f"   ❌ {display_name} - Run: pip install {display_name}")
            all_good = False
    
    print()
    
    # Check custom modules
    print("📦 Testing Custom Modules:")
    
    sys.path.insert(0, str(Path.cwd()))
    
    try:
        from models import bias_detector_ml
        print("   ✅ bias_detector_ml")
    except Exception as e:
        print(f"   ❌ bias_detector_ml - {e}")
        all_good = False
    
    try:
        from models import real_debiaser
        print("   ✅ real_debiaser")
    except Exception as e:
        print(f"   ❌ real_debiaser - {e}")
        all_good = False
    
    try:
        from utils import visualization
        print("   ✅ visualization")
    except Exception as e:
        print(f"   ❌ visualization - {e}")
        all_good = False
    
    print("\n" + "="*70)
    
    if all_good:
        print("✅ ALL CHECKS PASSED!")
        print("="*70)
        print("\n🚀 Ready to generate plots! Run:")
        print("   python generate_all_plots.py --samples 100")
    else:
        print("❌ SOME CHECKS FAILED")
        print("="*70)
        print("\n📝 Please fix the issues above before running plot generation.")
    
    print()
    
    return all_good


if __name__ == '__main__':
    verify_setup()