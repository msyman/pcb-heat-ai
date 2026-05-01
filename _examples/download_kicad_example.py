"""
Download and Test Real KiCad Projects
Downloads open-source KiCad projects from GitHub for testing
"""

import requests
import zipfile
import os
from pathlib import Path
import tempfile

# Real open-source KiCad projects
EXAMPLE_PROJECTS = {
    '1': {
        'name': 'Arduino Uno R3',
        'description': 'Official Arduino Uno R3 board (simple, ~10 components)',
        'url': 'https://github.com/arduino/ArduinoCore-avr/archive/refs/heads/master.zip',
        'note': 'Classic beginner board'
    },
    '2': {
        'name': 'Raspberry Pi Pico',
        'description': 'RPi Pico board design (medium complexity)',
        'url': 'https://github.com/raspberrypi/pico-examples/archive/refs/heads/master.zip',
        'note': 'Popular microcontroller'
    },
    '3': {
        'name': 'ESP32 Dev Board',
        'description': 'ESP32 development board (WiFi/BT)',
        'url': 'https://github.com/espressif/esp-idf/archive/refs/heads/master.zip',
        'note': 'IoT board'
    },
    '4': {
        'name': 'KiCad Demo Project',
        'description': 'Official KiCad demo project (best for testing)',
        'url': 'https://gitlab.com/kicad/demos/-/archive/master/demos-master.zip',
        'note': 'Small, well-structured'
    }
}

def download_file(url, output_path):
    """Download file with progress"""
    print(f"📥 Downloading from: {url}")
    
    try:
        response = requests.get(url, stream=True, timeout=30)
        response.raise_for_status()
        
        total_size = int(response.headers.get('content-length', 0))
        block_size = 8192
        
        with open(output_path, 'wb') as f:
            downloaded = 0
            for chunk in response.iter_content(block_size):
                if chunk:
                    f.write(chunk)
                    downloaded += len(chunk)
                    if total_size > 0:
                        percent = (downloaded / total_size) * 100
                        print(f"\r  Progress: {percent:.1f}% ({downloaded:,} / {total_size:,} bytes)", end='')
        
        print(f"\n✓ Downloaded: {output_path}")
        print(f"  Size: {os.path.getsize(output_path) / (1024*1024):.2f} MB")
        return True
        
    except Exception as e:
        print(f"\n❌ Download failed: {e}")
        return False

def find_kicad_files(directory):
    """Search for KiCad files in directory"""
    kicad_files = []
    
    for root, dirs, files in os.walk(directory):
        for file in files:
            if file.endswith('.kicad_pcb'):
                kicad_files.append(os.path.join(root, file))
    
    return kicad_files

def select_and_download():
    """Interactive project selection"""
    print("="*70)
    print("📦 Real KiCad Project Downloader")
    print("="*70)
    
    print("\nAvailable Projects:")
    for key, project in EXAMPLE_PROJECTS.items():
        print(f"\n[{key}] {project['name']}")
        print(f"    {project['description']}")
        print(f"    💡 {project['note']}")
    
    print("\n" + "="*70)
    
    # For automation, let's download the KiCad demo (option 4)
    choice = '4'
    
    if choice not in EXAMPLE_PROJECTS:
        print("Invalid choice!")
        return None
    
    project = EXAMPLE_PROJECTS[choice]
    print(f"\n✓ Selected: {project['name']}")
    
    # Create downloads directory
    download_dir = Path('kicad_examples')
    download_dir.mkdir(exist_ok=True)
    
    # Download
    zip_path = download_dir / f"{project['name'].replace(' ', '_')}.zip"
    
    if zip_path.exists():
        print(f"\n✓ Already downloaded: {zip_path}")
    else:
        if not download_file(project['url'], zip_path):
            return None
    
    # Extract
    extract_dir = download_dir / project['name'].replace(' ', '_')
    extract_dir.mkdir(exist_ok=True)
    
    print(f"\n📂 Extracting to: {extract_dir}")
    try:
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(extract_dir)
        print(f"✓ Extracted successfully")
    except Exception as e:
        print(f"❌ Extraction failed: {e}")
        return None
    
    # Find KiCad files
    print(f"\n🔍 Searching for .kicad_pcb files...")
    kicad_files = find_kicad_files(extract_dir)
    
    if not kicad_files:
        print("❌ No .kicad_pcb files found!")
        return None
    
    print(f"\n✓ Found {len(kicad_files)} KiCad project(s):")
    for i, file in enumerate(kicad_files, 1):
        rel_path = Path(file).relative_to(extract_dir)
        size_kb = os.path.getsize(file) / 1024
        print(f"  {i}. {rel_path} ({size_kb:.1f} KB)")
    
    # Return first project
    return kicad_files[0]

def main():
    # Try to download
    kicad_file = select_and_download()
    
    if not kicad_file:
        print("\n⚠️  Download failed. Using synthetic test instead.")
        return
    
    print("\n" + "="*70)
    print("✅ Download Complete!")
    print("="*70)
    print(f"\n📁 KiCad Project: {kicad_file}")
    print("\nNext steps:")
    print("  1. Create power.csv for this board")
    print("  2. Run: python test_real_kicad.py")
    print("="*70)
    
    return kicad_file

if __name__ == "__main__":
    main()
