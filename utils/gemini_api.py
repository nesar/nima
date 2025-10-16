"""
Google Gemini API Integration

This module provides a wrapper for calling the Google Generative AI API (Gemini models).
"""

import os
import traceback
from typing import Dict, Any

# Try to import Google Generative AI
try:
    import google.generativeai as genai
except ImportError:
    import subprocess
    import sys
    subprocess.run([sys.executable, "-m", "pip", "install", "google-generativeai"])
    import google.generativeai as genai

def call_gemini_api(system_prompt: str, user_prompt: str, model_name: str, api_key: str) -> Dict[str, Any]:
    """
    Call Google's Gemini API with error handling.
    
    Args:
        system_prompt: System instructions for the model
        user_prompt: User query or input
        model_name: Name of the Gemini model to use
        api_key: Google API key
        
    Returns:
        Dictionary with response content and metadata
    """
    try:
        # Configure the API key
        if not api_key:
            return {
                "content": "API key not set. Please provide your Google API key in the sidebar.",
                "success": False,
                "error": "API key not set"
            }
        
        # Configure the API
        genai.configure(api_key=api_key)
        
        # Set up the model configuration
        generation_config = {
            "temperature": 0.3,
            "top_p": 0.95,
            "top_k": 40,
            "max_output_tokens": 2048,
        }
        
        # Create the model
        model = genai.GenerativeModel(
            model_name=model_name,
            generation_config=generation_config
        )
        
        # Create the prompt by combining system and user prompts
        full_prompt = f"{system_prompt}\n\nUser query: {user_prompt}"
        
        # Generate the response
        response = model.generate_content(full_prompt)
        
        return {
            "content": response.text,
            "success": True,
            "error": None
        }
    except Exception as e:
        error_msg = f"Error calling Gemini API: {str(e)}"
        
        return {
            "content": f"I encountered an error when trying to process your request: {str(e)}. Please try again later or check your API key.",
            "success": False,
            "error": str(e)
        }
