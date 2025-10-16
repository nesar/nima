"""
RAG Agent for Physics Multi-Agent System

This module implements the research agent that retrieves and analyzes document information.
The RAG agent is responsible for:
1. Analyzing documents from the knowledge base to extract relevant information
2. Synthesizing information from multiple sources
3. Explaining complex physics concepts based on document content
4. Supporting answers with citations from the document
"""

import time
from typing import Dict, Any, List, Callable

from utils.gemini_api import call_gemini_api
from utils.prompt_templates import RAG_SYSTEM_PROMPT
from utils.context_builder import get_document_context

def rag_agent(
    user_input: str,
    manager_output: str,
    document_store: List[Dict[str, Any]],
    model: str,
    api_key: str,
    add_debug: Callable[[str], None],
    messages: List[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """
    RAG agent that retrieves and analyzes document information.
    
    Args:
        user_input: The user's query
        manager_output: Output from the manager agent
        document_store: List of documents in the knowledge base
        model: Gemini model to use
        api_key: Google API key
        add_debug: Function to add debug messages
        messages: Previous chat history messages for context
        
    Returns:
        Dictionary with response content and metadata
    """
    add_debug("RAG agent processing")
    
    # Document availability check
    if not document_store:
        add_debug("No documents available in knowledge base")
        return {
            "content": "No documents are available in the knowledge base. Response will be based on model knowledge only.",
            "success": True,
            "debug_info": {
                "document_count": 0,
                "time_taken": 0
            }
        }
    
    # Get context from documents
    add_debug(f"Getting context from {len(document_store)} documents")
    rag_context = get_document_context(document_store)
    
    # Log document names being used
    doc_names = [doc.get("name", "Unnamed") for doc in document_store]
    add_debug(f"Using documents: {', '.join(doc_names[:5])}" + 
             (f" and {len(doc_names) - 5} more" if len(doc_names) > 5 else ""))
             
    # Extract relevant conversation history if available
    conversation_context = ""
    if messages and len(messages) > 1:
        add_debug("Building conversation context for RAG agent")
        # Focus on the last few exchanges to keep context manageable
        relevant_msgs = messages[-6:] if len(messages) > 6 else messages
        conversation_context = "Previous conversation context:\n"
        for msg in relevant_msgs:
            prefix = "User: " if msg["role"] == "user" else "Assistant: "
            # For simplicity in the context, only include short content from messages
            content = msg["content"]
            if len(content) > 300:  # Only keep first 300 chars of each message
                content = content[:300] + "... [truncated]"
            conversation_context += f"{prefix}{content}\n\n"
        
        conversation_context += """
Note: If the user is referencing previous information or asking follow-up questions,
use this conversation context to provide continuity in your response.
"""
        add_debug(f"Added context from {len(relevant_msgs)} recent messages")
    
    # Construct prompt for RAG agent
    add_debug("Constructing research prompt")
    research_prompt = f"""The manager has delegated the following research task to you:
{conversation_context}
Original query: "{user_input}"

Research needed:
{manager_output}

Here is relevant document context from the knowledge base:
{rag_context}

Please provide detailed theoretical physics information related to this query.
If the documents contain relevant information, cite it specifically.
If the documents don't contain information needed to answer the query, state this clearly and provide general information based on your knowledge.
If this is a follow-up question, make sure to address it in the context of the previous conversation."""
    
    # Call Gemini API with research prompt
    add_debug("Calling Gemini API with research prompt")
    start_time = time.time()
    response = call_gemini_api(RAG_SYSTEM_PROMPT, research_prompt, model, api_key)
    end_time = time.time()
    add_debug(f"RAG agent received response in {end_time - start_time:.2f}s")
    
    # Analyze response content to check for citations
    content = response["content"]
    if "according to" in content.lower() or "cited in" in content.lower() or "reference:" in content.lower():
        add_debug("Response contains citations to documents")
    elif "no specific information" in content.lower() or "not found in" in content.lower():
        add_debug("Response indicates no relevant information found in documents")
    
    # Add timing and execution information
    response["debug_info"] = {
        "time_taken": end_time - start_time,
        "model": model,
        "document_count": len(document_store),
        "prompt_length": len(research_prompt),
    }
    
    return response