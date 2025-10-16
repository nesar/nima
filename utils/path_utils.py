"""
Path and Import Utilities

This module provides utilities for managing paths, imports, and project structure.
"""

import os
import sys
import shutil
from pathlib import Path
from typing import List, Optional
from datetime import datetime

def ensure_directories() -> List[str]:
    """
    Ensure all required directories exist.
    
    Returns:
        List of created directories
    """
    # Create main directories
    directories = [
        "./pdfs",
        "./tools",
        "./.streamlit",
    ]
    
    created = []
    for directory in directories:
        if not os.path.exists(directory):
            os.makedirs(directory)
            created.append(directory)
    
    # Create tools/__init__.py if it doesn't exist
    init_file = Path("./tools/__init__.py")
    if not init_file.exists():
        create_basic_init(init_file)
    
    return created

def create_basic_init(init_file: Path) -> None:
    """
    Create a basic __init__.py file.
    
    Args:
        init_file: Path to the __init__.py file
    """
    with open(init_file, "w") as f:
        f.write('"""\nPhysics Tools Package\n\n')
        f.write('This package provides tools for particle and nuclear physics calculations.\n')
        f.write('"""\n\n')
        f.write('# This file makes the directory a proper Python package\n')

def backup_file(filepath: str) -> str:
    """
    Create a backup of a file with timestamp.
    
    Args:
        filepath: Path to the file to backup
        
    Returns:
        Path to the backup file
    """
    if not os.path.exists(filepath):
        return ""
        
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_path = f"{filepath}.backup_{timestamp}"
    
    shutil.copy2(filepath, backup_path)
    return backup_path

def fix_import_paths() -> None:
    """
    Fix Python import paths to include project directories.
    """
    # Add the project root directory to Python path
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if project_root not in sys.path:
        sys.path.insert(0, project_root)
    
    # Add the tools directory to Python path
    tools_dir = os.path.join(project_root, "tools")
    if os.path.exists(tools_dir) and tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)

def add_tools_to_pythonpath() -> Optional[str]:
    """
    Add the tools directory to PYTHONPATH via .env file.
    
    Returns:
        Path to created .env file or None if failed
    """
    try:
        pythonpath_file = Path(".env")
        
        with open(pythonpath_file, "w") as f:
            f.write("# Environment variables for the Physics Multi-Agent System\n")
            f.write("# This file sets up the PYTHONPATH to include the tools directory\n\n")
            f.write("PYTHONPATH=$PYTHONPATH:$(pwd)\n")
        
        return str(pythonpath_file)
    except Exception:
        return None

def create_launcher_script() -> Optional[str]:
    """
    Create a launcher script for running the application.
    
    Returns:
        Path to created launcher script or None if failed
    """
    try:
        launcher_file = Path("run_physics_app.sh")
        
        with open(launcher_file, "w") as f:
            f.write("#!/bin/bash\n\n")
            f.write("# Launcher script for Physics Multi-Agent System\n\n")
            f.write("# Source environment variables\n")
            f.write("source .env\n\n")
            f.write("# Run the Streamlit app\n")
            f.write("streamlit run app.py\n")
        
        # Make the launcher executable
        os.chmod(launcher_file, 0o755)
        
        return str(launcher_file)
    except Exception:
        return None
