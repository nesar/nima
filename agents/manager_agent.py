"""
Manager Agent for Physics Multi-Agent System

This module implements the manager agent that coordinates the overall problem-solving process.
The manager agent is responsible for:
1. Understanding user queries about physics problems
2. Breaking down complex physics problems into manageable tasks
3. Delegating tasks to specialized agents (Research Agent and Code Agent)
4. Planning research approaches for physics problems
"""

import time
from typing import Dict, Any, Callable, List

from utils.gemini_api import call_gemini_api
from utils.prompt_templates import MANAGER_SYSTEM_PROMPT
from utils.context_builder import get_tools_info, get_python_tools_info

def manager_agent(
    user_input: str, 
    model: str, 
    api_key: str,
    add_debug: Callable[[str], None],
    messages: List[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """
    Manager agent that plans and coordinates the problem-solving process.
    
    Args:
        user_input: The user's query
        model: Gemini model to use
        api_key: Google API key
        add_debug: Function to add debug messages
        messages: Previous chat history messages for context
        
    Returns:
        Dictionary with response content and metadata
    """
    add_debug("Manager agent planning")
    
    # Get tools information
    tools_info = get_tools_info()
    python_tools_info = get_python_tools_info()
    
    # Add conversation context if available
    conversation_context = ""
    if messages and len(messages) > 0:
        add_debug("Building conversation context from previous messages")
        conversation_context = "Previous conversation context:\n"
        for msg in messages:
            prefix = "User: " if msg["role"] == "user" else "Assistant: "
            # Truncate very long messages
            content = msg["content"]
            if len(content) > 500:
                content = content[:500] + "... [truncated]"
            conversation_context += f"{prefix}{content}\n\n"
        
        # Add explicit instruction for handling follow-up questions
        conversation_context += """
IMPORTANT: The user's current message might be a follow-up question or request related to previous messages.
Consider the conversation context when planning your approach. If the user is referring to previous 
calculations, code, or information, make sure to reference and build upon that context.
"""
        add_debug(f"Added context from {len(messages)} previous messages")
    
    # Construct prompt for manager agent
    add_debug("Constructing manager planning prompt")
    manager_prompt = f"""Please analyze this physics query and break it down into tasks that need to be delegated to specialized agents:
{conversation_context}
Current Query: "{user_input}"

{tools_info}
{python_tools_info}

Please specify:
1. What research information is needed? (For the Research Agent)
2. What calculations or code might be helpful? (For the Code Agent)
3. Your initial plan for answering this question
4. Which Python tools from the available ones might be useful

Format your response with clear sections for each agent's tasks."""
    
    # Call Gemini API with manager prompt
    add_debug("Calling Gemini API with manager planning prompt")
    start_time = time.time()
    response = call_gemini_api(MANAGER_SYSTEM_PROMPT, manager_prompt, model, api_key)
    end_time = time.time()
    add_debug(f"Manager agent received response in {end_time - start_time:.2f}s")
    
    # Add timing and execution information
    response["debug_info"] = {
        "time_taken": end_time - start_time,
        "model": model,
        "prompt_length": len(manager_prompt),
    }
    
    # Parse response to identify plan components
    try:
        content = response["content"]
        if "Research" in content:
            add_debug("Identified research needs in manager plan")
        if "Code" in content or "Calculation" in content:
            add_debug("Identified code/calculation needs in manager plan")
        if "Python tools" in content:
            add_debug("Identified specific tools to use in manager plan")
    except Exception as e:
        add_debug(f"Error analyzing manager response: {str(e)}")
    
    return response