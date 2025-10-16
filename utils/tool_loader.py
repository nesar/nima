"""
Dynamic Tool Loader

This module provides utilities for dynamically loading Python tools from the tools directory.
These tools can then be used by the coding agent to perform physics calculations.
"""

import os
import sys
import glob
import importlib.util
import inspect
import time
import traceback
from typing import Dict, Any, Callable, Optional

def load_tools_from_directory(
    tools_dir: str = "./tools/", 
    add_debug: Optional[Callable[[str], None]] = None
) -> Dict[str, Any]:
    """
    Dynamically load Python tools from the tools directory.
    
    Args:
        tools_dir: Path to the tools directory
        add_debug: Function to add debug messages
        
    Returns:
        Dictionary of imported tools
    """
    # Get session state from streamlit
    import streamlit as st
    
    # Log function for debugging if provided
    log = add_debug if add_debug else lambda x: None
    
    if not os.path.exists(tools_dir):
        log(f"Tools directory not found: {tools_dir}")
        return {}
    
    # Find all Python files that don't start with underscore (skip __init__.py, etc.)
    py_files = [f for f in glob.glob(os.path.join(tools_dir, "*.py")) 
               if not os.path.basename(f).startswith('_')]
    
    log(f"Found {len(py_files)} Python files in {tools_dir}")
    
    for py_path in py_files:
        try:
            filename = os.path.basename(py_path)
            module_name = os.path.splitext(filename)[0]
            
            # Skip if already imported
            if module_name in st.session_state.imported_tools:
                log(f"Skipping already imported tool: {module_name}")
                continue
                
            log(f"Importing tool: {module_name} from {py_path}")
            
            # Import the module
            spec = importlib.util.spec_from_file_location(module_name, py_path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            
            # Get functions from the module
            module_functions = {}
            for name, obj in inspect.getmembers(module):
                if inspect.isfunction(obj) and not name.startswith('_'):
                    # Get function signature and docstring
                    signature = str(inspect.signature(obj))
                    docstring = obj.__doc__ if obj.__doc__ else "No documentation available"
                    module_functions[name] = {
                        "signature": signature,
                        "docstring": docstring,
                        "function": obj
                    }
            
            # Store the module and its functions
            st.session_state.imported_tools[module_name] = {
                "module": module,
                "functions": module_functions,
                "path": py_path,
                "added": time.strftime("%Y-%m-%d %H:%M:%S")
            }
            
            log(f"Successfully imported {len(module_functions)} functions from {module_name}")
            
        except Exception as e:
            log(f"Error importing tool {py_path}: {str(e)}")
            log(traceback.format_exc())
    
    return st.session_state.imported_tools

def create_tools_init_file(tools_dir: str = "./tools/") -> bool:
    """
    Create a comprehensive __init__.py file in the tools directory that exports all functions.
    
    Args:
        tools_dir: Path to the tools directory
        
    Returns:
        True if successful, False otherwise
    """
    if not os.path.exists(tools_dir):
        os.makedirs(tools_dir)
    
    # Get all Python files in the tools directory
    py_files = [f for f in glob.glob(os.path.join(tools_dir, "*.py")) 
              if not os.path.basename(f).startswith('_')]
    
    # Get all functions from all modules
    all_modules = {}
    all_functions = {}
    
    for py_file in py_files:
        try:
            module_name = os.path.splitext(os.path.basename(py_file))[0]
            
            # Import the module
            spec = importlib.util.spec_from_file_location(module_name, py_file)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            
            # Find all functions
            functions = {}
            for name, obj in inspect.getmembers(module):
                if inspect.isfunction(obj) and not name.startswith('_'):
                    functions[name] = obj
            
            all_modules[module_name] = functions
            for name, func in functions.items():
                # Check for function name conflicts
                if name in all_functions:
                    pass  # We'll let later modules override earlier ones
                all_functions[name] = (module_name, func)
        except Exception:
            continue
    
    # Create the __init__.py file
    init_file = os.path.join(tools_dir, "__init__.py")
    
    with open(init_file, "w") as f:
        # Header
        f.write('"""\nPhysics Tools Package\n\n')
        f.write('This package provides tools for particle and nuclear physics calculations.\n')
        f.write('All functions from all modules are exported at the package level.\n"""\n\n')
        
        # Import all modules
        for module_name in all_modules.keys():
            f.write(f"import tools.{module_name}\n")
        
        f.write("\n# Make modules available\n")
        for module_name in all_modules.keys():
            f.write(f"{module_name} = tools.{module_name}\n")
        
        f.write("\n# Export all functions from all modules\n")
        for func_name, (module_name, _) in all_functions.items():
            f.write(f"from tools.{module_name} import {func_name}\n")
        
        # Add a list of all functions for reference
        f.write("\n# List of all available functions\n")
        f.write("__all__ = [\n")
        for func_name in sorted(all_functions.keys()):
            f.write(f"    '{func_name}',\n")
        f.write("]\n")
    
    return True

def get_tools_documentation() -> str:
    """
    Generate documentation for all tools functions.
    
    Returns:
        Markdown string containing tool documentation
    """
    import streamlit as st
    
    if not st.session_state.imported_tools:
        return "No Python tools available."
    
    docs = "# Physics Tools Reference\n\n"
    
    for tool_name, tool_info in st.session_state.imported_tools.items():
        docs += f"## {tool_name}\n\n"
        
        for func_name, func_info in tool_info["functions"].items():
            docs += f"### `{func_name}{func_info['signature']}`\n\n"
            docstring = func_info["docstring"].strip()
            docs += f"{docstring}\n\n"
    
    return docs
