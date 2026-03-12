# """
# Models package initialization
# """

# from .bias_detector import BiasDetector
# from .bias_mitigator import BiasMitigator

# __all__ = ['BiasDetector', 'BiasMitigator']

"""
Models package initialization
Uses the enhanced rule-based bias detector for reliable performance
"""
from .bias_detector import BiasDetector

# Try to import BiasMitigator, but don't fail if it's not available
try:
    from .bias_mitigator import BiasMitigator
    __all__ = ['BiasDetector', 'BiasMitigator']
except ImportError:
    # If bias_mitigator doesn't exist, try real_debiaser
    try:
        from .real_debiaser import RealDebiaser
        __all__ = ['BiasDetector', 'RealDebiaser']
    except ImportError:
        print("⚠️ Warning: Debiaser module not found")
        __all__ = ['BiasDetector']