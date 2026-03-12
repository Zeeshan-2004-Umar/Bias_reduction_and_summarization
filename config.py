# """
# Configuration file for bias mitigation system
# """

# # Model paths for bias detection
# BIAS_MODELS = {
#     "gender": {
#         "model_name": "AymanKhan/gender-bias-classifier",
#         "tokenizer": "AymanKhan/gender-bias-classifier"
#     },
#     "political": {
#         "model_name": "matous-volf/political-leaning-deberta-large",
#         "tokenizer": "microsoft/deberta-v3-large"
#     },
#     "stereotype": {
#         "model_name": "Zeeshan2026/stereo_bias_classifier",
#         "tokenizer": "Zeeshan2026/stereo_bias_classifier"
#     },
#     "cultural": {
#         "model_name": "AymanKhan/cultural-bias-model",
#         "tokenizer": "AymanKhan/cultural-bias-model"
#     }
# }

# # Summarization model for bias mitigation
# SUMMARIZATION_MODEL = "facebook/bart-large-cnn"

# # Training configuration
# TRAINING_CONFIG = {
#     "learning_rate": 2e-5,
#     "batch_size": 4,
#     "num_epochs": 3,
#     "warmup_steps": 500,
#     "weight_decay": 0.01,
#     "max_length": 512,
#     "gradient_accumulation_steps": 4
# }

# # Bias threshold
# BIAS_THRESHOLD = 0.5

# # Output configuration
# MAX_SUMMARY_LENGTH = 300
# MIN_SUMMARY_LENGTH = 100

# # Device configuration
# DEVICE = "cuda"  # Will auto-detect in code


"""
Configuration file for bias mitigation system
"""

# Model paths for bias detection
BIAS_MODELS = {
    "gender": {
        "model_name": "AymanKhan/gender-bias-classifier",
        "tokenizer": "AymanKhan/gender-bias-classifier"
    },
    "political": {
        "model_name": "matous-volf/political-leaning-deberta-large",
        "tokenizer": "microsoft/deberta-v3-large"
    },
    "stereotype": {
        "model_name": "Zeeshan2026/stereo_bias_classifier",
        "tokenizer": "Zeeshan2026/stereo_bias_classifier"
    },
    "cultural": {
        "model_name": "AymanKhan/cultural-bias-model",
        "tokenizer": "AymanKhan/cultural-bias-model"
    }
}

# Debiasing model - NO CNN/DAILYMAIL!
# Using models trained for paraphrasing/neutralization
SUMMARIZATION_MODEL = "tuner007/pegasus_paraphrase"  # Better for neutral rewriting
# Fallback: "t5-base" with prefix "paraphrase:"

# Training configuration
TRAINING_CONFIG = {
    "learning_rate": 2e-5,
    "batch_size": 4,
    "num_epochs": 3,
    "warmup_steps": 500,
    "weight_decay": 0.01,
    "max_length": 512,
    "gradient_accumulation_steps": 4
}

# Bias threshold
BIAS_THRESHOLD = 0.5

# Output configuration
MAX_SUMMARY_LENGTH = 150
MIN_SUMMARY_LENGTH = 50

# Device configuration
DEVICE = "cuda"  # Will auto-detect in code