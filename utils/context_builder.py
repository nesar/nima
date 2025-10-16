"""
Context and Prompt Building

This module provides utilities for building context and prompts for different agents.
"""

from typing import Dict, Any, List

def get_tools_info() -> str:
    """
    Get information about available tools.
    
    Returns:
        String with tools information
    """
    # Get session state from streamlit
    import streamlit as st
    
    tools_info = "Available tools:\n"
    for tool, enabled in st.session_state.tools.items():
        if enabled:
            tools_info += f"- {tool.replace('_', ' ').title()}\n"
    
    return tools_info

def get_python_tools_info() -> str:
    """
    Get information about available Python tools.
    
    Returns:
        String with Python tools information
    """
    # Get session state from streamlit
    import streamlit as st
    
    if not st.session_state.imported_tools:
        return "No Python tools available."
    
    tools_imports = "Available Python tools that you can use in your code:\n"
    
    for tool_name, tool_info in st.session_state.imported_tools.items():
        tools_imports += f"- {tool_name}: "
        function_list = list(tool_info["functions"].keys())
        if len(function_list) > 5:
            # Show first 5 functions followed by count of remaining
            shown_funcs = function_list[:5]
            tools_imports += f"Contains functions: {', '.join(shown_funcs)}, and {len(function_list) - 5} more\n"
        else:
            tools_imports += f"Contains functions: {', '.join(function_list)}\n"
    
    return tools_imports

def get_document_context(document_store: List[Dict[str, Any]], max_chars: int = 10000) -> str:
    """
    Get context from documents in the document store.
    
    Args:
        document_store: List of documents
        max_chars: Maximum number of characters per document
        
    Returns:
        String with document context
    """
    if not document_store:
        return "No documents available in knowledge base."
    
    context = "DOCUMENT KNOWLEDGE BASE:\n\n"
    
    for doc in document_store:
        # Truncate very long documents
        content = doc["content"]
        if len(content) > max_chars:
            content = content[:max_chars] + "... [Document truncated due to length]"
        
        # Add source information if available
        source_info = f" (Source: {doc.get('source', 'user-uploaded')})" if "source" in doc else ""
        context += f"--- DOCUMENT: {doc['name']}{source_info} ---\n{content}\n\n"
    
    return context

def build_context_for_simple_agent(
    user_input: str,
    messages: List[Dict[str, Any]],
    tools: Dict[str, bool],
    imported_tools: Dict[str, Any],
    document_store: List[Dict[str, Any]]
) -> str:
    """
    Build full context for the simple agent, including chat history, tools, and documents.
    
    Args:
        user_input: User query
        messages: Chat history
        tools: Enabled tools
        imported_tools: Imported Python tools
        document_store: Document store
        
    Returns:
        Full context string
    """
    # Prepare the chat history with clear formatting
    chat_history = ""
    for msg in messages:
        role_prefix = "User: " if msg["role"] == "user" else "Assistant: "
        
        # For assistant messages that have code_id, note that there was code execution
        if msg["role"] == "assistant" and "code_id" in msg:
            # Truncate very long assistant messages to keep context manageable
            content = msg["content"]
            if len(content) > 1000:
                content = content[:1000] + "... [content truncated for brevity]"
            chat_history += f"{role_prefix}{content}\n(Code was executed with this response)\n\n"
        else:
            chat_history += f"{role_prefix}{msg['content']}\n\n"
    
    # Prepare RAG context if enabled
    rag_context = ""
    if tools.get("rag", False):
        rag_context = f"\n\nRelevant Document Context:\n{get_document_context(document_store)}"
    
    # Add tools information
    tools_context = get_tools_info()
    
    # Add Python tools information
    python_tools_context = ""
    if imported_tools:
        python_tools_context = f"\n\nPython Tools Available:\n{get_python_tools_info()}"
    
    # Combine all context
    if chat_history:
        # Explicitly instruct the model to maintain conversation context
        conversation_instructions = """
IMPORTANT: This is a multi-turn conversation. The user's current question may be a follow-up
to previous messages. Use the chat history to understand context when answering the current question.
If the user refers to previous calculations, code, or information, reference that context in your response.
"""
        full_context = f"{conversation_instructions}\n\nChat history:\n{chat_history}\n\nAvailable tools:\n{tools_context}\n{rag_context}{python_tools_context}\n\nCurrent question: {user_input}"
    else:
        full_context = f"Available tools:\n{tools_context}\n{rag_context}{python_tools_context}\n\nQuestion: {user_input}"
    
    return full_context

def build_tools_import_guide() -> str:
    """
    Build a guide for importing and using tools.
    
    Returns:
        String with import guide
    """
    # Get session state from streamlit
    import streamlit as st
    
    if not st.session_state.imported_tools:
        return "No Python tools available."
    
    guide = "## How to Import and Use Physics Tools\n\n"
    guide += "You can import the physics tools in your code in several ways:\n\n"
    
    guide += "### Method 1: Import specific functions directly\n"
    guide += "```python\n"
    guide += "# Import specific functions\n"
    
    # Get some example functions
    example_funcs = []
    for tool_info in st.session_state.imported_tools.values():
        for func_name in tool_info["functions"].keys():
            example_funcs.append(func_name)
            if len(example_funcs) >= 3:
                break
        if len(example_funcs) >= 3:
            break
    
    if example_funcs:
        guide += f"from tools import {', '.join(example_funcs)}\n"
    else:
        guide += "from tools import function_name\n"
    guide += "```\n\n"
    
    guide += "### Method 2: Import entire modules\n"
    guide += "```python\n"
    guide += "# Import specific modules\n"
    
    # Get some example modules
    example_modules = list(st.session_state.imported_tools.keys())[:3]
    if example_modules:
        guide += f"from tools import {', '.join(example_modules)}\n"
    else:
        guide += "from tools import module_name\n"
    guide += "```\n\n"
    
    guide += "### Method 3: Import the entire tools package\n"
    guide += "```python\n"
    guide += "# Import the tools package\n"
    guide += "import tools\n"
    
    # Example usage
    if example_funcs:
        guide += f"\n# Then use functions with the tools prefix\ntools.{example_funcs[0]}()\n"
    else:
        guide += "\n# Then use functions with the tools prefix\ntools.function_name()\n"
    guide += "```\n\n"
    
    return guide
