"""
Physics Multi-Agent System - Utils Package

This package contains utility modules for the physics multi-agent system:
- gemini_api: Google Gemini API integration
- code_executor: Python code execution and debugging
- pdf_processor: PDF processing and management
- tool_loader: Dynamic loading of physics tools
- prompt_templates: System prompts for agents
- context_builder: Context and prompt building
- path_utils: Path and import utilities
"""

from utils.gemini_api import call_gemini_api
from utils.code_executor import (
    execute_python_code, 
    extract_python_code, 
    ai_debug_code
)
from utils.pdf_processor import (
    load_pdfs_from_directory, 
    process_uploaded_pdf, 
    remove_document
)
from utils.tool_loader import (
    load_tools_from_directory, 
    create_tools_init_file, 
    get_tools_documentation
)
from utils.prompt_templates import (
    PHYSICS_SYSTEM_PROMPT,
    MANAGER_SYSTEM_PROMPT,
    RAG_SYSTEM_PROMPT,
    CODE_SYSTEM_PROMPT
)
from utils.context_builder import (
    get_tools_info,
    get_python_tools_info,
    get_document_context,
    build_context_for_simple_agent,
    build_tools_import_guide
)
from utils.path_utils import (
    ensure_directories,
    create_basic_init,
    backup_file,
    fix_import_paths,
    add_tools_to_pythonpath,
    create_launcher_script
)

__all__ = [
    'call_gemini_api',
    'execute_python_code',
    'extract_python_code',
    'ai_debug_code',
    'load_pdfs_from_directory',
    'process_uploaded_pdf',
    'remove_document',
    'load_tools_from_directory',
    'create_tools_init_file',
    'get_tools_documentation',
    'PHYSICS_SYSTEM_PROMPT',
    'MANAGER_SYSTEM_PROMPT',
    'RAG_SYSTEM_PROMPT',
    'CODE_SYSTEM_PROMPT',
    'get_tools_info',
    'get_python_tools_info',
    'get_document_context',
    'build_context_for_simple_agent',
    'build_tools_import_guide',
    'ensure_directories',
    'create_basic_init',
    'backup_file',
    'fix_import_paths',
    'add_tools_to_pythonpath',
    'create_launcher_script'
]
