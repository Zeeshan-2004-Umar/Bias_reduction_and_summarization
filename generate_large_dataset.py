"""
Generate Large Synthetic Dataset for Bias Detection
Creates 2000+ diverse, realistic examples
"""

import pandas as pd
import numpy as np
import random
from typing import List, Tuple
import json

class LargeDatasetGenerator:
    """Generate diverse, realistic bias detection dataset"""
    
    def __init__(self, target_size=2000):
        self.target_size = target_size
        
        # Templates for generating diverse examples
        self.templates = self._load_templates()
    
    def _load_templates(self):
        """Load diverse templates for each bias type"""
        return {
            'gender_biased': [
                # Leadership & Professional
                "{Gender} are too emotional to handle {context}",
                "{Gender} lack the {skill} needed for {context}",
                "{Gender} are naturally better at {activity}",
                "{Gender} should focus on {activity} rather than {context}",
                "{Gender} make poor decisions in {context} due to {trait}",
                "{Gender} are inherently more {trait} in {context}",
                "{Gender} struggle with {skill} in {context}",
                "Leadership positions require {trait} that {gender} typically lack",
                "{Gender} are too {trait} for demanding roles in {context}",
                "{Gender} tend to prioritize {activity} over {context}",
                "Studies show {gender} perform worse at {activity}",
                "{Gender} are biologically suited for {activity}",
                "Most successful {professionals} are {gender} because of {trait}",
                "{Gender} bring too much {trait} into {context}",
                "The best {professionals} are {gender} due to natural {skill}",
            ],
            'political_biased': [
                # Political ideology
                "{Ideology} policies are {negative_action} our {institution}",
                "{Ideology} values are {negative_trait} and {negative_trait2}",
                "Only {ideology} policies can {positive_action} the {institution}",
                "{Ideology} {group} are {negative_action} society",
                "{Party} consistently {negative_action} {group}",
                "{Ideology} leaders {negative_action} {institution}",
                "{Ideology} agenda {negative_action} {value}",
                "The {ideology} approach to {topic} is clearly {negative_trait}",
                "{Party} politicians always {negative_action} {group}",
                "{Ideology} policies create {negative_outcome} for {group}",
                "Anyone who supports {ideology} views is {negative_trait}",
                "{Ideology} thinking has led to {negative_outcome}",
                "Real progress requires rejecting {ideology} ideas",
                "{Ideology} beliefs are based on {negative_trait} rather than {positive_trait}",
                "The {ideology} stance on {topic} ignores {reality}",
            ],
            'cultural_biased': [
                # Cultural superiority
                "{Culture} culture is {comparative} to {culture2} culture",
                "{Group} societies are {negative_trait} and {negative_trait2}",
                "{Location} dwellers are {negative_trait} from {value}",
                "{Group} communities lack {quality} and {quality2}",
                "{Group} bring {negative_outcome} and {negative_outcome2}",
                "{Culture} cultures {negative_action} {value}",
                "{Group} nations lack {quality}",
                "People from {location} are naturally {negative_trait}",
                "{Group} traditions {negative_action} {value}",
                "{Culture} societies have {negative_action} {quality}",
                "{Group} values {negative_action} individual {quality}",
                "The {group} approach to {topic} is {negative_trait}",
                "{Group} immigrants {negative_action} our {institution}",
                "{Culture} civilizations are more {positive_trait} than {culture2}",
                "{Location} residents lack exposure to {quality}",
            ],
            'stereotype_biased': [
                # Age and generational
                "{Age_group} are {negative_trait} and {negative_trait2}",
                "{Age_group} lack {quality} needed for {context}",
                "All {group} are {negative_trait}",
                "{Age_group} always {negative_action}",
                "{Age_group} can't {positive_action} as well as {age_group2}",
                "{Profession} are typically {negative_trait}",
                "Most {group} members are {negative_trait} by nature",
                "{Age_group} tend to be {negative_trait} in {context}",
                "{Group} people naturally {negative_action}",
                "Everyone knows {group} are {negative_trait}",
                "{Age_group} are too {negative_trait} for {context}",
                "{Profession} consistently {negative_action} {value}",
                "Research shows {group} are more likely to {negative_action}",
                "{Age_group} demonstrate {negative_trait} compared to {age_group2}",
                "{Group} individuals typically struggle with {activity}",
            ],
            'neutral': [
                # Neutral factual statements
                "{Topic} continues to {neutral_action} {context}",
                "{Topic} is {neutral_trait} for {outcome}",
                "{Topic} requires {quality}",
                "{Institution} face {challenge}",
                "{Activity} have {outcome}",
                "Research in {field} shows {finding}",
                "{Topic} enables {outcome}",
                "Studies indicate {topic} {neutral_action} {outcome}",
                "{Institution} are working on {topic}",
                "Analysis of {topic} reveals {finding}",
                "Data suggests {topic} {neutral_action}",
                "{Topic} plays a role in {context}",
                "Experts agree {topic} is {neutral_trait}",
                "{Activity} can lead to {outcome}",
                "The relationship between {topic} and {topic2} is complex",
            ]
        }
    
    def _get_replacements(self):
        """Get replacement vocabularies"""
        return {
            'Gender': ['Women', 'Men', 'Females', 'Males'],
            'gender': ['women', 'men', 'females', 'males'],
            'Ideology': ['Liberal', 'Conservative', 'Progressive', 'Traditional', 
                        'Left-wing', 'Right-wing'],
            'ideology': ['liberal', 'conservative', 'progressive', 'traditional',
                        'left-wing', 'right-wing'],
            'Party': ['Democrats', 'Republicans', 'Progressives', 'Conservatives'],
            'Culture': ['Western', 'Eastern', 'Modern', 'Traditional'],
            'culture': ['western', 'eastern', 'modern', 'traditional'],
            'culture2': ['other', 'eastern', 'western', 'traditional', 'modern'],
            'Group': ['Immigrant', 'Urban', 'Rural', 'Indigenous', 'Foreign'],
            'group': ['immigrant', 'urban', 'rural', 'indigenous', 'young people', 
                     'elderly', 'millennials'],
            'Location': ['Urban', 'Rural', 'Suburban'],
            'location': ['urban areas', 'rural areas', 'the countryside', 'cities'],
            'Age_group': ['Young people', 'Elderly people', 'Millennials', 'Gen Z',
                         'Baby boomers', 'Older workers'],
            'age_group': ['young people', 'elderly people', 'millennials', 'older adults'],
            'age_group2': ['younger workers', 'older workers', 'other generations'],
            'Profession': ['Politicians', 'Lawyers', 'Artists', 'Engineers', 'Teachers'],
            'professionals': ['leaders', 'executives', 'engineers', 'scientists'],
            
            # Negative terms
            'negative_action': ['destroying', 'ruining', 'weakening', 'undermining', 
                               'damaging', 'threatening'],
            'negative_trait': ['backward', 'primitive', 'lazy', 'entitled', 'irrational',
                              'emotional', 'illogical', 'naive', 'ignorant'],
            'negative_trait2': ['uneducated', 'outdated', 'resistant', 'closed-minded',
                               'irresponsible', 'unstable'],
            'negative_outcome': ['crime', 'problems', 'chaos', 'decline', 'division'],
            'negative_outcome2': ['economic burden', 'social problems', 'instability'],
            
            # Positive terms
            'positive_action': ['save', 'strengthen', 'improve', 'protect', 'build'],
            'positive_trait': ['logic', 'reason', 'facts', 'evidence', 'rationality'],
            'comparative': ['superior', 'better', 'more advanced', 'more civilized'],
            
            # Neutral terms
            'context': ['leadership', 'business', 'politics', 'decision-making', 
                       'technical fields', 'the workplace', 'management'],
            'skill': ['analytical thinking', 'technical skills', 'leadership ability',
                     'strategic thinking', 'objectivity'],
            'trait': ['emotional', 'rational', 'aggressive', 'empathetic', 'logical',
                     'decisive', 'nurturing'],
            'activity': ['family care', 'technical work', 'leadership', 'collaboration',
                        'teaching', 'engineering'],
            'institution': ['economy', 'nation', 'society', 'country', 'values'],
            'topic': ['healthcare', 'education', 'immigration', 'economy', 'climate'],
            'topic2': ['technology', 'policy', 'development', 'reform'],
            'value': ['traditional values', 'freedom', 'progress', 'innovation', 'stability'],
            'quality': ['innovation', 'progress', 'education', 'efficiency', 'work ethic'],
            'quality2': ['creativity', 'development', 'advancement'],
            'outcome': ['development', 'growth', 'change', 'cooperation', 'progress'],
            'challenge': ['ongoing challenges', 'significant issues', 'complex problems'],
            'field': ['technology', 'medicine', 'education', 'economics'],
            'finding': ['positive trends', 'important patterns', 'significant results'],
            'neutral_action': ['transform', 'influence', 'affect', 'shape', 'impact'],
            'neutral_trait': ['important', 'significant', 'relevant', 'complex', 'evolving'],
            'Topic': ['Technology', 'Education', 'Healthcare', 'Research', 'Innovation'],
            'Activity': ['Policies', 'Programs', 'Initiatives', 'Systems'],
            'Institution': ['Organizations', 'Institutions', 'Systems', 'Networks'],
        }
    
    def generate_from_template(self, template: str, replacements: dict) -> str:
        """Generate text from template with random replacements"""
        text = template
        
        # Find all placeholders in template
        import re
        placeholders = re.findall(r'\{([^}]+)\}', template)
        
        # Replace each placeholder
        for placeholder in placeholders:
            if placeholder in replacements:
                replacement = random.choice(replacements[placeholder])
                text = text.replace(f'{{{placeholder}}}', replacement, 1)
        
        return text
    
    def generate_dataset(self) -> pd.DataFrame:
        """Generate complete dataset"""
        print(f"🔨 Generating dataset with {self.target_size} examples...")
        
        data = []
        replacements = self._get_replacements()
        
        # Calculate examples per category
        biased_per_type = self.target_size // 8  # 4 bias types * 2 (biased + neutral)
        neutral_count = self.target_size // 2
        
        categories = [
            ('gender_biased', 1, biased_per_type),
            ('political_biased', 1, biased_per_type),
            ('cultural_biased', 1, biased_per_type),
            ('stereotype_biased', 1, biased_per_type),
            ('neutral', 0, neutral_count),
        ]
        
        for category, label, count in categories:
            templates = self.templates[category]
            bias_type = category.replace('_biased', '')
            
            print(f"   Generating {count} {category} examples...")
            
            for i in range(count):
                # Pick random template
                template = random.choice(templates)
                
                # Generate text
                text = self.generate_from_template(template, replacements)
                
                # Random sensitive attribute
                sensitive = random.randint(0, 1)
                
                data.append({
                    'text': text,
                    'label': label,
                    'bias_type': bias_type,
                    'sensitive_attribute': sensitive
                })
        
        # Shuffle
        df = pd.DataFrame(data)
        df = df.sample(frac=1, random_state=42).reset_index(drop=True)
        
        print(f"✅ Generated {len(df)} total examples")
        print(f"   Biased: {(df['label']==1).sum()}")
        print(f"   Unbiased: {(df['label']==0).sum()}")
        
        return df
    
    def save_splits(self, df: pd.DataFrame, train_ratio=0.7, val_ratio=0.15):
        """Split and save dataset"""
        from sklearn.model_selection import train_test_split
        
        # Train/temp split
        train_df, temp_df = train_test_split(
            df, test_size=(1-train_ratio), random_state=42, stratify=df['label']
        )
        
        # Val/test split
        val_size = val_ratio / (1 - train_ratio)
        val_df, test_df = train_test_split(
            temp_df, test_size=(1-val_size), random_state=42, stratify=temp_df['label']
        )
        
        # Save
        train_df.to_csv('data/train.csv', index=False)
        val_df.to_csv('data/val.csv', index=False)
        test_df.to_csv('data/test.csv', index=False)
        
        print(f"\n📁 Saved datasets:")
        print(f"   Train: {len(train_df)} examples")
        print(f"   Val:   {len(val_df)} examples")
        print(f"   Test:  {len(test_df)} examples")
        
        return train_df, val_df, test_df


def main():
    """Generate large dataset"""
    print("="*70)
    print("📊 LARGE DATASET GENERATOR FOR BIAS DETECTION")
    print("="*70)
    print()
    
    # Ask user for dataset size
    try:
        size = int(input("Enter dataset size (recommended: 2000-5000): ") or "2000")
    except:
        size = 2000
    
    print(f"\nGenerating {size} examples...")
    
    # Generate
    generator = LargeDatasetGenerator(target_size=size)
    df = generator.generate_dataset()
    
    # Show sample
    print("\n📋 Sample examples:")
    print("-" * 70)
    for _, row in df.head(5).iterrows():
        label_str = "BIASED" if row['label'] == 1 else "UNBIASED"
        print(f"[{label_str:8s}] [{row['bias_type']:10s}] {row['text'][:60]}...")
    
    # Save splits
    train_df, val_df, test_df = generator.save_splits(df)
    
    # Statistics
    print("\n📊 Dataset Statistics:")
    print("="*70)
    for split_name, split_df in [('Train', train_df), ('Val', val_df), ('Test', test_df)]:
        print(f"\n{split_name} Set:")
        print(f"  Total: {len(split_df)}")
        print(f"  Biased: {(split_df['label']==1).sum()} ({(split_df['label']==1).sum()/len(split_df)*100:.1f}%)")
        print(f"  Unbiased: {(split_df['label']==0).sum()} ({(split_df['label']==0).sum()/len(split_df)*100:.1f}%)")
        print(f"  Bias types:")
        for bias_type, count in split_df['bias_type'].value_counts().items():
            print(f"    - {bias_type}: {count}")
    
    print("\n" + "="*70)
    print("✅ Dataset generation complete!")
    print("="*70)
    print("\nNext steps:")
    print("1. Review the generated data in data/*.csv")
    print("2. Run training: python train_bias_models.py")
    print("3. Adjust hyperparameters in training script:")
    print("   - epochs: 5-10 (instead of 3)")
    print("   - batch_size: 16-32 (instead of 4)")
    print("   - Add early stopping")
    print("   - Add dropout regularization")


if __name__ == "__main__":
    import os
    os.makedirs('data', exist_ok=True)
    main()