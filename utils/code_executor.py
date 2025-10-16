"""
Python Code Execution and Debugging

This module provides utilities for executing Python code, handling errors,
and automatically debugging and fixing issues in the code.
"""

import os
import sys
import io
import re
import traceback
import importlib
from typing import Dict, Any, Tuple, Callable, Optional
import base64
from io import BytesIO
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import time

from utils.gemini_api import call_gemini_api

def extract_python_code(text: str) -> Optional[str]:
    """
    Extract Python code blocks from text.
    
    Args:
        text: Text containing code blocks
        
    Returns:
        Extracted Python code or None if no code found
    """
    # Find Python code blocks (```python ... ```)
    python_blocks = re.findall(r'```python(.*?)```', text, re.DOTALL)
    
    if python_blocks:
        # Join all blocks if there are multiple
        return "\n\n".join(block.strip() for block in python_blocks)
    
    # If no python blocks found, try to find any code blocks
    code_blocks = re.findall(r'```(.*?)```', text, re.DOTALL)
    if code_blocks:
        return "\n\n".join(block.strip() for block in code_blocks)
    
    return None

def execute_python_code(
    code: str, 
    imported_tools: Dict[str, Any],
    auto_install: bool = False,
    add_debug: Optional[Callable[[str], None]] = None
) -> Dict[str, Any]:
    """
    Execute Python code and capture output and plots.
    
    Args:
        code: Python code to execute
        imported_tools: Dictionary of imported tools modules
        auto_install: Whether to automatically install missing packages
        add_debug: Function to add debug messages
        
    Returns:
        Dictionary with execution results, outputs, and errors
    """
    result = {
        "success": False,
        "output": "",
        "error": None,
        "plot": None,
        "package_installation": None
    }
    
    # Log function for debugging if provided
    log = add_debug if add_debug else lambda x: None
    
    # Check for required packages and install if needed
    if auto_install:
        success, message = handle_package_dependencies(code, log)
        result["package_installation"] = message
        if not success:
            result["error"] = f"Package installation failed: {message}"
            return result
    
    # Capture stdout
    old_stdout = sys.stdout
    new_stdout = io.StringIO()
    sys.stdout = new_stdout
    
    # Capture current plots
    plt.close('all')
    
    # Check if tools directory exists and add it to sys.path
    tools_dir = os.path.abspath("./tools")
    if os.path.exists(tools_dir) and tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    
    try:
        # Create a namespace for execution
        namespace = {
            "np": np,
            "pd": pd,
            "plt": plt,
            "time": time
        }
        
        # Add imported tools to namespace
        for tool_name, tool_info in imported_tools.items():
            namespace[tool_name] = tool_info["module"]
            
            # Also add individual functions to namespace
            for func_name, func_info in tool_info["functions"].items():
                namespace[func_name] = func_info["function"]
        
        # Execute the code
        exec(code, namespace)
        
        # Get output
        output = new_stdout.getvalue()
        result["output"] = output
        result["success"] = True
        
        # Check if plot was created
        if plt.get_fignums():
            buf = BytesIO()
            plt.savefig(buf, format="png")
            buf.seek(0)
            result["plot"] = base64.b64encode(buf.getvalue()).decode('utf-8')
        
    except Exception as e:
        error_message = f"{type(e).__name__}: {str(e)}"
        result["error"] = error_message
        
        # Check if error is due to missing package
        if isinstance(e, ImportError) or "No module named" in str(e):
            missing_package = str(e).split("'")[1] if "'" in str(e) else str(e).split("module named ")[1].split()[0]
            
            # Check if the missing package might be a local module
            if missing_package in imported_tools:
                result["error"] += f"\n\nTry importing {missing_package} using 'from tools import {missing_package}' instead."
            else:
                # Add installation suggestion
                result["error"] += f"\n\nMissing package: {missing_package}. Consider enabling auto-installation in the settings."
                
                # If auto-install is on, try to install the package
                if auto_install:
                    success, message = install_package(missing_package, log)
                    if success:
                        result["error"] += f"\nAutomatically installed {missing_package}. Please run the code again."
                    else:
                        result["error"] += f"\nFailed to install {missing_package}: {message}"
        
        log(f"Code execution error: {error_message}")
    finally:
        # Reset stdout
        sys.stdout = old_stdout
    
    return result

def extract_required_packages(code: str) -> list:
    """
    Extract required packages from Python code.
    
    Args:
        code: Python code to analyze
        
    Returns:
        List of package names that appear in import statements
    """
    # Regex patterns for different import styles
    import_patterns = [
        r'^\s*import\s+([a-zA-Z0-9_., ]+)(?:\s+as\s+[a-zA-Z0-9_]+)?$',  # import xyz or import xyz as abc
        r'^\s*from\s+([a-zA-Z0-9_.]+)\s+import'  # from xyz import ...
    ]
    
    # List of standard library modules to skip
    stdlib_modules = [
        'os', 'sys', 'time', 'math', 'random', 're', 'json', 'datetime', 
        'collections', 'itertools', 'functools', 'io', 'glob', 'traceback',
        'typing', 'tempfile', 'base64', 'inspect', 'importlib', 'uuid',
        'pathlib', 'shutil', 'subprocess', 'logging'
    ]
    
    # Common scientific packages that are likely already installed
    scientific_packages = [
        'numpy', 'pandas', 'matplotlib', 'scipy', 'sklearn', 'seaborn',
        'sympy', 'statsmodels'
    ]
    
    # Get all module names in the tools directory
    tools_dir = os.path.abspath("./tools")
    tool_modules = []
    if os.path.exists(tools_dir):
        tool_modules = [
            os.path.splitext(f)[0] for f in os.listdir(tools_dir) 
            if os.path.isfile(os.path.join(tools_dir, f)) and f.endswith('.py')
        ]
    
    # Packages to ignore (standard libs, scientific and local tools)
    ignore_packages = stdlib_modules + scientific_packages + tool_modules + ['tools']
    
    required_packages = set()
    
    # Process the code line by line to avoid matching across lines
    for line in code.split('\n'):
        for pattern in import_patterns:
            matches = re.findall(pattern, line)
            for match in matches:
                # Handle multiple imports in one line (e.g., import numpy, pandas, matplotlib)
                for package in match.split(','):
                    # Get the base package name (e.g., 'numpy.random' -> 'numpy')
                    base_package = package.strip().split('.')[0]
                    base_package = base_package.split(' as ')[0].strip()  # Handle "import numpy as np"
                    
                    # Skip empty, standard library modules and already included packages
                    if base_package and base_package not in ignore_packages:
                        required_packages.add(base_package)
    
    return list(required_packages)

def handle_package_dependencies(code: str, log_func: Callable[[str], None]) -> Tuple[bool, str]:
    """
    Analyze code for required packages and install them if needed.
    
    Args:
        code: Python code to execute
        log_func: Function to log debug information
        
    Returns:
        Tuple of (success, message)
    """
    # Extract required packages
    required_packages = extract_required_packages(code)
    
    if not required_packages:
        return True, "No additional packages required"
    
    # Install required packages
    installation_results = []
    for package in required_packages:
        log_func(f"Installing package: {package}")
        success, message = install_package(package, log_func)
        installation_results.append((package, success, message))
    
    # Generate result message
    result_message = "\n".join([f"{pkg}: {'✓' if success else '✗'} {msg}" 
                              for pkg, success, msg in installation_results])
    
    # Check if all installations were successful
    all_successful = all(success for _, success, _ in installation_results)
    
    return all_successful, result_message

def install_package(package_name: str, log_func: Callable[[str], None]) -> Tuple[bool, str]:
    """
    Dynamically install a Python package.
    
    Args:
        package_name: Name of the package to install
        log_func: Function to log debug information
        
    Returns:
        Tuple of (success, message)
    """
    import subprocess
    import importlib
    
    # Check if package is already installed
    try:
        importlib.import_module(package_name)
        return True, f"Package '{package_name}' is already installed."
    except ImportError:
        pass
    
    # Install the package
    try:
        log_func(f"Installing package: {package_name}")
        subprocess.check_call([sys.executable, "-m", "pip", "install", package_name])
        
        # Verify installation
        try:
            importlib.import_module(package_name)
            return True, f"Successfully installed '{package_name}'."
        except ImportError:
            return False, f"Package '{package_name}' was installed but cannot be imported."
    except Exception as e:
        return False, f"Error installing '{package_name}': {str(e)}"

def inspect_tool_function(function_name: str, imported_tools: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """
    Inspect a function from the tools modules to get its signature.
    
    Args:
        function_name: Name of the function to inspect
        imported_tools: Dictionary of imported tools
        
    Returns:
        Function signature information or None if not found
    """
    import inspect
    
    # Check all tools modules for the function
    for tool_name, tool_info in imported_tools.items():
        for func_name, func_info in tool_info["functions"].items():
            if func_name == function_name:
                return {
                    "name": func_name,
                    "signature": func_info["signature"],
                    "docstring": func_info["docstring"],
                    "module": tool_name
                }
    
    # Also check functions imported directly
    try:
        # Add tools directory to path if not already there
        tools_dir = os.path.abspath("./tools")
        if tools_dir not in sys.path:
            sys.path.insert(0, tools_dir)
            
        # Try to import tools package
        import tools
        
        # Check if function exists in tools
        if hasattr(tools, function_name):
            func = getattr(tools, function_name)
            return {
                "name": function_name,
                "signature": str(inspect.signature(func)),
                "docstring": func.__doc__ or "No documentation available",
                "module": "tools"
            }
    except Exception:
        pass
    
    return None

def ai_debug_code(
    code: str, 
    error_message: str,
    model: str,
    api_key: str,
    imported_tools: Dict[str, Any],
    add_debug: Optional[Callable[[str], None]] = None
) -> Tuple[str, str]:
    """
    Use AI to debug code based on error messages.
    
    Args:
        code: The original code that produced the error
        error_message: The error message
        model: Gemini model to use
        api_key: Google API key
        imported_tools: Dictionary of imported tools
        add_debug: Function to add debug messages
        
    Returns:
        Tuple of (debugged_code, debug_notes)
    """
    log = add_debug if add_debug else lambda x: None
    log(f"AI attempting to debug code error: {error_message}")
    
    # Extract function name from TypeError about arguments
    arg_error_match = re.search(r'(\w+)\(\) takes .* but \d+ were given', error_message)
    if arg_error_match:
        function_name = arg_error_match.group(1)
        log(f"Found function with argument mismatch: {function_name}")
        
        # Get the function signature
        func_info = inspect_tool_function(function_name, imported_tools)
        if func_info:
            log(f"Found function signature: {func_info['name']}{func_info['signature']}")
            
            # Fix the function call
            lines = code.split('\n')
            for i, line in enumerate(lines):
                if function_name in line and '(' in line and ')' in line:
                    # Add a comment about the fix
                    lines.insert(i, f"# Fixed function call for {function_name}{func_info['signature']}")
                    break
            
            return '\n'.join(lines), f"Detected incorrect function call to {function_name}. Added signature information as a comment."
    
    # Try AI-based debugging for other error types
    debug_prompt = f"""
I need to debug this Python code:

```python
{code}
```

The error message is:
{error_message}

Please fix the code to resolve this error. Only return the fixed code, nothing else.
"""
    
    try:
        response = call_gemini_api(
            "You are a Python debugging expert. Fix code errors precisely and return only the fixed code.", 
            debug_prompt, 
            model, 
            api_key
        )
        
        if response["success"]:
            # Extract code from response
            fixed_code = extract_python_code(response["content"])
            if fixed_code:
                return fixed_code, f"AI-debugged code based on error: {error_message}"
            else:
                return code, "AI debugging failed to extract fixed code"
        else:
            return code, "AI debugging API call failed"
    except Exception as e:
        log(f"Error in AI debugging: {str(e)}")
        return code, "Error occurred during AI debugging"
