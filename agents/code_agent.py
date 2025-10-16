"""
Code Agent for Physics Multi-Agent System

This module implements the code agent that writes, executes, and debugs Python code.
The code agent is responsible for:
1. Writing Python code for physics simulations and calculations
2. Creating visualizations for physics data using matplotlib
3. Handling numerical methods for solving physics problems
4. Implementing computational approaches to physics questions
5. Debugging and fixing code automatically
"""

import time
import uuid
from typing import Dict, Any, List, Tuple, Callable, Optional

from utils.gemini_api import call_gemini_api
from utils.prompt_templates import CODE_SYSTEM_PROMPT
from utils.code_executor import execute_python_code, extract_python_code, ai_debug_code

def code_agent(
    user_input: str,
    manager_output: str,
    imported_tools: Dict[str, Any],
    model: str,
    api_key: str,
    add_debug: Callable[[str], None],
    max_debug_attempts: int = 3,
    messages: List[Dict[str, Any]] = None
) -> Tuple[Dict[str, Any], str]:
    """
    Code agent that writes and executes Python code.
    
    Args:
        user_input: The user's query
        manager_output: Output from the manager agent
        imported_tools: Dictionary of imported Python tools
        model: Gemini model to use
        api_key: Google API key
        add_debug: Function to add debug messages
        max_debug_attempts: Maximum number of debugging attempts
        messages: Previous chat history messages for context
        
    Returns:
        Tuple of (response_dict, code_id)
    """
    add_debug("Code agent processing")
    
    # Prepare tools imports information
    tools_imports = ""
    if imported_tools:
        add_debug(f"Preparing information about {len(imported_tools)} available tools")
        tools_imports = "Available Python tools that you can use in your code:\n"
        for tool_name, tool_info in imported_tools.items():
            tools_imports += f"- {tool_name}: "
            function_list = list(tool_info["functions"].keys())
            tools_imports += f"Contains functions: {', '.join(function_list)}\n"
            add_debug(f"Tool '{tool_name}' with {len(function_list)} functions available")
    
    # Extract recent code history if available
    code_history = ""
    if messages and len(messages) > 0:
        add_debug("Checking for recent code history")
        # Look for recent code outputs in the last few exchanges
        for msg in reversed(messages):
            if msg["role"] == "assistant" and "code_id" in msg:
                # Found a message with code, check if it matches a key request pattern
                if user_input.lower().strip() in [
                    "show me the code",
                    "can you provide the code",
                    "can you share the code",
                    "can you provide me the codes as well",
                    "can you show the code",
                    "what's the code",
                    "what is the code",
                    "code please",
                    "provide code",
                    "can I see the code"
                ]:
                    # User is specifically asking for code from the last response
                    add_debug("User is requesting code from previous response")
                    code_info = extract_last_code_result(messages)
                    if code_info:
                        add_debug(f"Found relevant code from previous conversation with ID: {code_info['code_id']}")
                        code_history = f"""
The user is requesting code from the previous discussion. Here's what was discussed:

{code_info['description']}

The user now wants to see the full code for this. Make sure to provide a complete, executable solution.
"""
                        break
                
                # For normal conversations, extract relevant code context
                add_debug("Found previous code context for reference")
                code_history = "Previous code context (for reference):\n"
                # Get content around code blocks for context
                content = msg["content"]
                for line in content.split('\n'):
                    if '```python' in line or '```' in line:
                        code_history += f"{line}\n"
                        
                # Provide guidance for follow-up code requests        
                code_history += """
If the user is asking for enhancements, modifications, or follow-up on previous code,
make sure to build upon the existing approach rather than starting from scratch.
"""
                break
    
    # Construct prompt for code agent
    add_debug("Constructing code agent prompt")
    code_prompt = f"""The manager has delegated the following coding task to you:
{code_history}
Original query: "{user_input}"

Computational task:
{manager_output}

{tools_imports}

Please provide Python code, calculations, and matplotlib visualizations that would help answer this query.
Make sure your code is complete, executable, and imports all necessary libraries (numpy, matplotlib, pandas).
If appropriate, use the specialized physics tools that are available.
Use matplotlib for all visualizations and ensure your code is well-commented.
IMPORTANT: When importing tools, use the pattern 'from tools import function_name' or 'import tools'."""
    
    # Call Gemini API with code prompt
    add_debug("Calling Gemini API with code prompt")
    start_time = time.time()
    response = call_gemini_api(CODE_SYSTEM_PROMPT, code_prompt, model, api_key)
    end_time = time.time()
    add_debug(f"Code agent received response in {end_time - start_time:.2f}s")
    
    # Add timing information
    response["debug_info"] = {
        "time_taken": end_time - start_time,
        "model": model,
        "prompt_length": len(code_prompt),
    }
    
    # Extract and execute code
    code_id = None
    code_text = extract_python_code(response["content"])
    
    if code_text:
        add_debug(f"Extracted {len(code_text)} characters of Python code")
        code_preview = code_text[:100].replace('\n', ' ') + "..." if len(code_text) > 100 else code_text
        add_debug(f"Code preview: {code_preview}")
        
        # Execute the code with potential debugging
        add_debug("Executing code")
        result = execute_python_code(
            code_text, 
            imported_tools,
            auto_install=True,
            add_debug=add_debug
        )
        
        # If there's an error, try to debug it
        debug_attempt = 0
        debug_history = []
        
        while result["error"] and debug_attempt < max_debug_attempts:
            debug_attempt += 1
            add_debug(f"Code execution failed. Debug attempt {debug_attempt}/{max_debug_attempts}")
            add_debug(f"Error: {result['error'][:200]}...")
            
            # Try to debug the code
            add_debug("Attempting to debug code automatically")
            debugged_code, debug_notes = ai_debug_code(
                code_text, 
                result["error"],
                model,
                api_key,
                imported_tools,
                add_debug
            )
            
            debug_history.append({
                "attempt": debug_attempt,
                "error": result["error"],
                "notes": debug_notes
            })
            
            if debugged_code == code_text:
                add_debug("Debugging did not change the code. Stopping debug attempts.")
                break
            
            # Update the code
            code_text = debugged_code
            changes_preview = debugged_code[:100].replace('\n', ' ') + "..." if len(debugged_code) > 100 else debugged_code
            add_debug(f"Debugged code preview: {changes_preview}")
            
            # Execute the debugged code
            add_debug("Executing debugged code")
            result = execute_python_code(
                code_text, 
                imported_tools,
                auto_install=True,
                add_debug=add_debug
            )
            
            if not result["error"]:
                add_debug("Debug successful! Code now executes without errors")
                result["debug_history"] = debug_history
                break
        
        # Generate a unique ID for this code execution
        code_id = str(uuid.uuid4())
        add_debug(f"Generated code execution ID: {code_id}")
        
        # Add debug history if debugging was attempted
        if debug_attempt > 0:
            result["debug_history"] = debug_history
        
        # Save the result in session state
        from streamlit import session_state
        session_state.code_outputs[code_id] = result
        
        # Add code execution info to response debug info
        response["debug_info"]["code_execution"] = {
            "success": not bool(result["error"]),
            "debug_attempts": debug_attempt,
            "plot_generated": bool(result["plot"])
        }
        
        # Log completion status
        if result["error"]:
            add_debug(f"Code execution completed with errors: {result['error'][:150]}...")
        else:
            add_debug("Code execution completed successfully")
            if result["plot"]:
                add_debug("Generated visualization plot")
            if result["output"]:
                output_preview = result["output"][:100].replace('\n', ' ') + "..." if len(result["output"]) > 100 else result["output"]
                add_debug(f"Output preview: {output_preview}")
    else:
        add_debug("No Python code found in the response")
    
    return response, code_id

def extract_last_code_result(messages: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """
    Extract information about the last code execution result from conversation history.
    
    Args:
        messages: Chat history messages
        
    Returns:
        Dictionary with code information or None if no relevant code found
    """
    for msg in reversed(messages):
        if msg["role"] == "assistant" and "code_id" in msg:
            # Get the context of what the code was about
            # Let's try to extract a sentence or paragraph discussing it
            content = msg["content"]
            description = ""
            
            # Try to get a relevant description
            lines = content.split('\n')
            for i, line in enumerate(lines):
                if "code" in line.lower() or "calculate" in line.lower() or "compute" in line.lower():
                    # Found a potential description
                    start = max(0, i-2)
                    end = min(len(lines), i+3)
                    description = "\n".join(lines[start:end])
                    break
            
            if not description and len(content) > 200:
                # If no specific description found, take the beginning of the content
                description = content[:200] + "..."
            elif not description:
                description = content
                
            return {
                "code_id": msg["code_id"],
                "description": description
            }
    
    return None