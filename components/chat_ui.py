"""
Chat Interface Component

This module provides UI components for displaying chat messages and code outputs.
"""

import streamlit as st
from typing import Dict, Any, List

def display_chat_messages(
    messages: List[Dict[str, Any]], 
    code_outputs: Dict[str, Any],
    debug_mode: bool = False
) -> None:
    """
    Display chat messages in the Streamlit UI.
    
    Args:
        messages: List of chat messages
        code_outputs: Dictionary of code execution outputs
        debug_mode: Whether to show debug information
    """
    for message in messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            
            # Display code output if available
            if message["role"] == "assistant" and "code_id" in message:
                code_id = message["code_id"]
                if code_id in code_outputs:
                    display_code_output(code_id, code_outputs)
            
            # Show debug info if enabled
            if debug_mode and "debug_info" in message and message["debug_info"]:
                with st.expander("Debug Info"):
                    st.write(message["debug_info"])

def display_code_output(code_id: str, code_outputs: Dict[str, Any]) -> None:
    """
    Display code execution output, errors, and plots.

    Args:
        code_id: ID of the code execution
        code_outputs: Dictionary of code execution outputs
    """
    code_output = code_outputs[code_id]

    st.markdown("""
    <style>
    .code-output-box {
        border-left: 3px solid #9c27b0;
        background-color: #f8f9fa;
        padding: 10px;
        margin-bottom: 10px;
    }
    .code-error-box {
        border-left: 3px solid #f44336;
        background-color: #ffebee;
        padding: 10px;
        margin-bottom: 10px;
    }
    .code-debug-box {
        border-left: 3px solid #2196f3;
        background-color: #e3f2fd;
        padding: 10px;
        margin-bottom: 10px;
    }
    </style>
    """, unsafe_allow_html=True)

    if code_output["output"]:
        with st.expander("📟 Code Output", expanded=True):
            st.markdown('<div class="code-output-box">', unsafe_allow_html=True)
            st.code(code_output["output"])
            st.markdown('</div>', unsafe_allow_html=True)

    if code_output["error"]:
        with st.expander("⚠️ Error", expanded=True):
            st.markdown('<div class="code-error-box">', unsafe_allow_html=True)
            st.error(code_output["error"])
            st.markdown('</div>', unsafe_allow_html=True)

    if "debug_history" in code_output and code_output["debug_history"]:
        with st.expander("🐞 Debug History", expanded=False):
            st.markdown('<div class="code-debug-box">', unsafe_allow_html=True)
            for attempt in code_output["debug_history"]:
                st.markdown(f"**Attempt {attempt['attempt']}**")
                st.error(f"Error: {attempt['error']}")
                st.info(f"Debug note: {attempt['notes']}")
            st.markdown('</div>', unsafe_allow_html=True)

    if code_output["plot"]:
        st.image(f"data:image/png;base64,{code_output['plot']}")