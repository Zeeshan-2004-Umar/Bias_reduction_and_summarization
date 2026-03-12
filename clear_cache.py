"""
Clear HuggingFace cache to fix corrupted tokenizer
"""

import os
import shutil
from pathlib import Path

def clear_huggingface_cache():
    """Clear HuggingFace cache directory"""
    
    # Common cache locations
    cache_dirs = [
        Path.home() / ".cache" / "huggingface",
        Path.home() / ".cache" / "torch",
    ]
    
    print("="*70)
    print("🧹 CLEARING HUGGINGFACE CACHE")
    print("="*70)
    
    for cache_dir in cache_dirs:
        if cache_dir.exists():
            print(f"\n📂 Found cache: {cache_dir}")
            try:
                # Just remove the problematic model
                model_cache = cache_dir / "hub" / "models--AymanKhan--gender-bias-classifier"
                if model_cache.exists():
                    print(f"   🗑️  Removing: {model_cache}")
                    shutil.rmtree(model_cache)
                    print("   ✅ Removed gender classifier cache")
                else:
                    print("   ℹ️  No gender classifier cache found")
            except Exception as e:
                print(f"   ⚠️  Error: {e}")
        else:
            print(f"\n📂 Cache not found: {cache_dir}")
    
    print("\n" + "="*70)
    print("✅ CACHE CLEANUP COMPLETE")
    print("="*70)
    print("\nNow try running the app again:")
    print("   python app_dark.py")

if __name__ == "__main__":
    clear_huggingface_cache()