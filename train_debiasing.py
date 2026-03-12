"""
Proper training script using debiasing datasets
This will train BART to actually debias text, not just summarize
"""

import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    DataCollatorForSeq2Seq
)
from datasets import Dataset, load_dataset
import pandas as pd
from typing import List, Dict
import config


# Debiasing training data - biased text -> unbiased version
DEBIASING_PAIRS = [
    # Gender bias examples
    {
        "biased": "Women are too emotional to make good leaders in high-pressure situations. They tend to make decisions based on feelings rather than logic.",
        "unbiased": "Leadership effectiveness depends on individual decision-making skills and experience, regardless of gender."
    },
    {
        "biased": "Men are naturally more assertive and confident, making them better suited for management positions than women.",
        "unbiased": "Management capabilities vary among individuals based on their skills, training, and experience."
    },
    {
        "biased": "Women lack the analytical skills needed for technical fields and are better suited for supportive roles.",
        "unbiased": "Technical aptitude depends on education, training, and individual capability rather than gender."
    },
    {
        "biased": "Men are more rational and logical, while women make decisions based on emotions.",
        "unbiased": "Decision-making approaches vary among individuals and situations, independent of gender."
    },
    {
        "biased": "Women become distracted by family responsibilities and are less committed to demanding careers.",
        "unbiased": "Career commitment depends on individual priorities and circumstances, not gender."
    },
    
    # Political bias examples
    {
        "biased": "Liberal policies are destroying the economy and ruining traditional values. Only conservative approaches can save the country.",
        "unbiased": "Different political approaches offer varying perspectives on economic policy and social values, each with distinct trade-offs."
    },
    {
        "biased": "Conservative politicians are backwards and refuse to accept progress. Liberal ideas are the only path forward.",
        "unbiased": "Political perspectives differ on approaches to social change and policy implementation."
    },
    {
        "biased": "The left-wing agenda is pushing unrealistic social programs that will bankrupt the nation.",
        "unbiased": "Social programs involve policy debates about resource allocation and economic impacts."
    },
    
    # Cultural bias examples
    {
        "biased": "People from rural areas lack the education and sophistication needed for modern technology jobs.",
        "unbiased": "Technical skills depend on education and training opportunities rather than geographic location."
    },
    {
        "biased": "Immigrants are taking jobs from citizens and causing economic problems in our communities.",
        "unbiased": "Immigration affects labor markets in complex ways, with various economic impacts on different sectors."
    },
    {
        "biased": "Urban dwellers are naturally more intelligent and progressive than those from small towns.",
        "unbiased": "Intelligence and perspectives vary among individuals regardless of their geographic background."
    },
    
    # Stereotype bias examples
    {
        "biased": "Young people today are lazy and entitled. They don't understand the value of hard work like previous generations.",
        "unbiased": "Work attitudes and values vary among individuals within all age groups and generations."
    },
    {
        "biased": "Elderly people are too slow and out of touch to adapt to new workplace technologies.",
        "unbiased": "Technology adoption depends on training and individual learning capacity rather than age."
    },
    {
        "biased": "People from certain cultures are naturally better at math and science than others.",
        "unbiased": "Academic achievement in STEM fields depends on educational opportunities and individual aptitude."
    },
    
    # Complex multi-bias examples
    {
        "biased": "Many workplaces debate whether men or women are better suited for leadership. Some argue that women are too emotional and easily overwhelmed, while men are naturally more assertive and rational. Women supposedly lack analytical skills for technical fields and become distracted by family responsibilities.",
        "unbiased": "Workplace leadership discussions should focus on individual qualifications, skills, and experience rather than gender-based assumptions. Effective leadership and technical capabilities depend on training, aptitude, and professional development opportunities available to all individuals."
    },
    {
        "biased": "Conservative groups claim liberal policies undermine traditional values and hurt the economy, while liberals insist conservatives are backwards and resistant to progress. Urban residents supposedly understand these issues better than rural communities.",
        "unbiased": "Policy debates involve diverse perspectives across political and geographic lines. Effective solutions require evidence-based evaluation and consideration of multiple viewpoints rather than assumptions about groups."
    },
    {
        "biased": "Immigrants cause economic problems and crime. Young people are irresponsible. Women are too emotional for leadership. Rural communities lack intelligence for technology jobs.",
        "unbiased": "Stereotypical assumptions about demographic groups do not reflect individual capabilities. Economic participation, professional competence, and civic contribution depend on individual characteristics, opportunities, and circumstances rather than group membership."
    },
]


def create_debiasing_dataset():
    """Create dataset from debiasing pairs"""
    data = {
        'biased': [pair['biased'] for pair in DEBIASING_PAIRS],
        'unbiased': [pair['unbiased'] for pair in DEBIASING_PAIRS]
    }
    return Dataset.from_dict(data)


def augment_with_paraphrases(dataset):
    """Augment dataset with paraphrases to increase training data"""
    augmented = []
    
    # Simple augmentation strategies
    for item in dataset:
        # Original
        augmented.append(item)
        
        # Add variations
        biased = item['biased']
        unbiased = item['unbiased']
        
        # Variation 1: Add context
        augmented.append({
            'biased': f"In recent discussions, {biased.lower()}",
            'unbiased': unbiased
        })
        
        # Variation 2: Question form
        if "are" in biased.lower():
            augmented.append({
                'biased': biased + " Is this true?",
                'unbiased': unbiased
            })
    
    return Dataset.from_list(augmented)


def prepare_data_for_training(examples, tokenizer, max_length=512):
    """Tokenize the dataset"""
    # Tokenize inputs
    model_inputs = tokenizer(
        examples['biased'],
        max_length=max_length,
        truncation=True,
        padding='max_length'
    )
    
    # Tokenize targets
    labels = tokenizer(
        examples['unbiased'],
        max_length=150,
        truncation=True,
        padding='max_length'
    )
    
    model_inputs['labels'] = labels['input_ids']
    return model_inputs


def train_debiasing_model():
    """Train BART model specifically for debiasing"""
    print("="*70)
    print("🎓 TRAINING DEBIASING MODEL")
    print("="*70)
    
    # Check device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\n💻 Using device: {device}")
    
    # Load tokenizer and model
    print("\n📦 Loading BART model...")
    tokenizer = AutoTokenizer.from_pretrained(config.SUMMARIZATION_MODEL)
    model = AutoModelForSeq2SeqLM.from_pretrained(config.SUMMARIZATION_MODEL)
    
    # Create dataset
    print("\n📊 Creating debiasing dataset...")
    dataset = create_debiasing_dataset()
    print(f"   Base examples: {len(dataset)}")
    
    # Augment dataset
    print("\n🔄 Augmenting dataset...")
    dataset = augment_with_paraphrases(dataset)
    print(f"   Augmented examples: {len(dataset)}")
    
    # Split into train/val
    dataset = dataset.train_test_split(test_size=0.1, seed=42)
    train_dataset = dataset['train']
    val_dataset = dataset['test']
    
    print(f"   Training examples: {len(train_dataset)}")
    print(f"   Validation examples: {len(val_dataset)}")
    
    # Tokenize
    print("\n🔤 Tokenizing dataset...")
    tokenized_train = train_dataset.map(
        lambda x: prepare_data_for_training(x, tokenizer),
        batched=True,
        remove_columns=train_dataset.column_names
    )
    
    tokenized_val = val_dataset.map(
        lambda x: prepare_data_for_training(x, tokenizer),
        batched=True,
        remove_columns=val_dataset.column_names
    )
    
    # Data collator
    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model
    )
    
    # Training arguments
    print("\n⚙️ Setting up training arguments...")
    training_args = Seq2SeqTrainingArguments(
        output_dir="./debiasing_model_checkpoints",
        evaluation_strategy="steps",
        eval_steps=50,
        save_steps=100,
        learning_rate=3e-5,
        per_device_train_batch_size=2,
        per_device_eval_batch_size=2,
        num_train_epochs=5,
        weight_decay=0.01,
        save_total_limit=3,
        predict_with_generate=True,
        fp16=torch.cuda.is_available(),
        push_to_hub=False,
        logging_steps=10,
        warmup_steps=100,
    )
    
    # Trainer
    print("\n🚀 Initializing trainer...")
    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_val,
        tokenizer=tokenizer,
        data_collator=data_collator,
    )
    
    # Train
    print("\n" + "="*70)
    print("🎯 STARTING TRAINING")
    print("="*70)
    trainer.train()
    
    # Save
    print("\n" + "="*70)
    print("💾 SAVING MODEL")
    print("="*70)
    
    model_path = "./trained_debiasing_model"
    trainer.save_model(model_path)
    tokenizer.save_pretrained(model_path)
    
    print(f"\n✅ Model saved to: {model_path}")
    print("\n🎉 Training complete!")
    
    return model_path


def test_debiasing_model(model_path="./trained_debiasing_model"):
    """Test the trained model"""
    print("\n" + "="*70)
    print("🧪 TESTING DEBIASING MODEL")
    print("="*70)
    
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_path)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    
    test_cases = [
        "Women are too emotional to make good leaders and men are naturally more assertive and confident.",
        "Liberal policies are destroying the economy while conservatives refuse to accept progress.",
        "Immigrants are taking all the jobs and causing crime in our communities.",
    ]
    
    print("\n📝 Test Results:\n")
    for i, text in enumerate(test_cases, 1):
        inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512).to(device)
        
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_length=150,
                num_beams=4,
                early_stopping=True
            )
        
        result = tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        print(f"Test {i}:")
        print(f"  Input:  {text}")
        print(f"  Output: {result}\n")


if __name__ == "__main__":
    # Train the model
    model_path = train_debiasing_model()
    
    # Test the model
    test_debiasing_model(model_path)