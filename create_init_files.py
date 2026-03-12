"""
Create all necessary __init__.py files
Run this once: python create_init_files.py
"""

from pathlib import Path

def create_init_files():
    """Create __init__.py files for all packages"""
    
    # List of directories that need __init__.py
    directories = [
        'models',
        'utils',
        'evaluation',
        'config',
        'data',
        'training',
    ]
    
    print("Creating __init__.py files...\n")
    
    for directory in directories:
        dir_path = Path(directory)
        
        # Create directory if it doesn't exist
        dir_path.mkdir(parents=True, exist_ok=True)
        
        # Create __init__.py
        init_file = dir_path / '__init__.py'
        
        if not init_file.exists():
            with open(init_file, 'w', encoding='utf-8') as f:
                f.write(f'"""{directory} package"""\n')
            print(f"✅ Created {init_file}")
        else:
            print(f"⏭️  {init_file} already exists")
    
    # Create subdirectories
    subdirs = [
        'data/raw',
        'data/processed',
        'checkpoints',
        'logs',
        'outputs',
        'outputs/visualizations'
    ]
    
    print("\nCreating subdirectories...\n")
    
    for subdir in subdirs:
        Path(subdir).mkdir(parents=True, exist_ok=True)
        print(f"✅ Created directory: {subdir}")
    
    print("\n" + "="*60)
    print("✨ All directories and __init__.py files created!")
    print("="*60)
    print("\nYou can now run:")
    print("  python run_plots.py --samples 100")
    print("="*60)

if __name__ == '__main__':
    create_init_files()