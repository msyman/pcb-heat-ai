"""
Workspace Cleanup Script
Removes old checkpoint files and organizes project structure
"""

import os
import shutil
from pathlib import Path

# Define what to keep and what to remove
CHECKPOINT_PATTERNS = [
    '*.checkpoint_*',  # All checkpoint files
    'fem_training_data_*.pkl',  # Old FEM training data
    'runaway_training_data.pkl',  # Old runaway training data
    'runaway_train_small.pkl',  # Old small training data
]

OLD_MODELS = [
    'heat_model.pth',  # Old single-component model
    'heat_model_fem_quick.pth',  # Old FEM model
    'runaway_model_small.pth',  # Old runaway model
]

OLD_IMAGES = [
    'prediction.png',  # Old training visualization
    'heat_model_fem_quick_training.png',
    'runaway_model_small_training.png',
    'fem_vs_analytical.png',
    'synthetic_pcb_example.png',
    'test_results.png',
]

OLD_DOCS = [
    'COLAB_TRAINING.md',
    'DEPLOYMENT.md',
    'FEM_ANALYSIS.md',
    'FEM_IMPLEMENTATION_COMPLETE.md',
    'LAUNCH_PLAN.md',
    'ROADMAP.md',
    'STATUS.md',
    'WEEK1_PLAN.md',  # Superseded by WEEK_BY_WEEK_PLAN.md
]

ARCHIVE_DIR = Path('_archive_old_files')


def get_file_size_mb(filepath):
    """Get file size in MB"""
    try:
        return os.path.getsize(filepath) / (1024 * 1024)
    except:
        return 0


def cleanup_workspace(dry_run=True):
    """
    Clean up workspace by moving old files to archive
    
    Args:
        dry_run: If True, only print what would be done (safe mode)
    """
    project_root = Path(__file__).parent
    
    print("=" * 70)
    print("PCB Heat AI - Workspace Cleanup")
    print("=" * 70)
    
    if dry_run:
        print("\n🔍 DRY RUN MODE - No files will be deleted")
        print("Run with: python cleanup_workspace.py --execute")
    else:
        print("\n⚠️  EXECUTE MODE - Files will be moved to _archive_old_files/")
        response = input("Continue? (yes/no): ")
        if response.lower() != 'yes':
            print("Cancelled.")
            return
    
    # Create archive directory
    archive_dir = project_root / ARCHIVE_DIR
    if not dry_run:
        archive_dir.mkdir(exist_ok=True)
    
    total_size_mb = 0
    files_to_move = []
    
    # Find checkpoint files
    print("\n" + "=" * 70)
    print("📦 CHECKPOINT FILES (training data)")
    print("=" * 70)
    
    for pattern in CHECKPOINT_PATTERNS:
        for filepath in project_root.glob(pattern):
            if filepath.is_file():
                size_mb = get_file_size_mb(filepath)
                total_size_mb += size_mb
                files_to_move.append(('checkpoint', filepath, size_mb))
                print(f"  📄 {filepath.name:<50} {size_mb:>8.1f} MB")
    
    # Find old models
    print("\n" + "=" * 70)
    print("🤖 OLD MODEL FILES")
    print("=" * 70)
    
    for model_name in OLD_MODELS:
        filepath = project_root / model_name
        if filepath.exists():
            size_mb = get_file_size_mb(filepath)
            total_size_mb += size_mb
            files_to_move.append(('model', filepath, size_mb))
            print(f"  🤖 {filepath.name:<50} {size_mb:>8.1f} MB")
    
    # Find old images
    print("\n" + "=" * 70)
    print("🖼️  OLD VISUALIZATION FILES")
    print("=" * 70)
    
    for img_name in OLD_IMAGES:
        filepath = project_root / img_name
        if filepath.exists():
            size_mb = get_file_size_mb(filepath)
            total_size_mb += size_mb
            files_to_move.append(('image', filepath, size_mb))
            print(f"  🖼️  {filepath.name:<50} {size_mb:>8.1f} MB")
    
    # Find old docs
    print("\n" + "=" * 70)
    print("📝 OLD DOCUMENTATION FILES")
    print("=" * 70)
    
    for doc_name in OLD_DOCS:
        filepath = project_root / doc_name
        if filepath.exists():
            size_mb = get_file_size_mb(filepath)
            total_size_mb += size_mb
            files_to_move.append(('doc', filepath, size_mb))
            print(f"  📝 {filepath.name:<50} {size_mb:>8.1f} MB")
    
    # Summary
    print("\n" + "=" * 70)
    print("📊 SUMMARY")
    print("=" * 70)
    print(f"Total files to archive: {len(files_to_move)}")
    print(f"Total size: {total_size_mb:.1f} MB")
    
    if not dry_run and files_to_move:
        print("\n🚀 Moving files to archive...")
        
        # Create subdirectories in archive
        (archive_dir / 'checkpoints').mkdir(exist_ok=True)
        (archive_dir / 'models').mkdir(exist_ok=True)
        (archive_dir / 'images').mkdir(exist_ok=True)
        (archive_dir / 'docs').mkdir(exist_ok=True)
        
        for file_type, filepath, size_mb in files_to_move:
            if file_type == 'checkpoint':
                dest_dir = archive_dir / 'checkpoints'
            elif file_type == 'model':
                dest_dir = archive_dir / 'models'
            elif file_type == 'image':
                dest_dir = archive_dir / 'images'
            else:  # doc
                dest_dir = archive_dir / 'docs'
            
            try:
                shutil.move(str(filepath), str(dest_dir / filepath.name))
                print(f"  ✓ Moved: {filepath.name}")
            except Exception as e:
                print(f"  ❌ Error moving {filepath.name}: {e}")
        
        print(f"\n✅ Cleanup complete! Files moved to: {archive_dir}")
    
    elif not files_to_move:
        print("\n✨ Workspace is already clean!")
    
    else:
        print(f"\n💡 To execute cleanup, run: python cleanup_workspace.py --execute")
    
    # Show what will remain
    print("\n" + "=" * 70)
    print("📂 CURRENT PROJECT STRUCTURE (KEEP)")
    print("=" * 70)
    print("""
✅ Core Application Files:
   app.py                  - Current multi-component demo
   app_runaway.py          - Thermal runaway predictor demo
   
✅ Data & Simulation:
   data_generator.py       - Original synthetic PCB generator
   data_generator_v2.py    - NEW: Image-based data generator
   thermal_simulator.py    - FEM and analytical solvers
   kicad_parser.py         - NEW: KiCad project parser
   
✅ Models:
   models/
     ├── __init__.py
     └── unet_v2.py        - NEW: U-Net architecture
   
✅ Training Scripts:
   train.py                - Original training script
   train_v2.py             - NEW: U-Net training pipeline
   train_fem.py            - FEM-based training
   train_runaway.py        - Runaway detection training
   train_colab.py          - Colab-specific script
   
✅ Testing:
   test.py                 - Tests for original model
   test_runaway.py         - Tests for runaway model
   diagnose.py             - Diagnostic utilities
   
✅ Documentation:
   README.md               - Project overview
   GETTING_STARTED.md      - NEW: Quick start guide
   WEEK_BY_WEEK_PLAN.md    - NEW: 4-week implementation plan
   requirements.txt        - Dependencies
    """)
    
    print("=" * 70)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Clean up PCB Heat AI workspace')
    parser.add_argument('--execute', action='store_true',
                       help='Actually move files (default is dry-run)')
    
    args = parser.parse_args()
    
    cleanup_workspace(dry_run=not args.execute)
