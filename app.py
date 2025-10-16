#!/usr/bin/env python3
"""
Physics Multi-Agent System

A Streamlit application that provides a conversational interface for particle and nuclear physics
research using a multi-agent approach with Google's Gemini API.
"""

import os
import sys
import time
import streamlit as st
import uuid
from typing import Dict, Any, List

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from utils.pdf_processor import load_pdfs_from_directory
from utils.tool_loader import load_tools_from_directory
from utils.code_executor import execute_python_code, extract_python_code
from utils.path_utils import ensure_directories
from agents.manager_agent import manager_agent
from agents.rag_agent import rag_agent
from agents.code_agent import code_agent
from components.sidebar import render_sidebar
from components.chat_ui import display_chat_messages, display_code_output
from components.agent_logs import display_agent_logs, add_agent_log

st.set_page_config(
    page_title="Dr. NIMA",
    page_icon="⚛️",
    layout="wide",
    initial_sidebar_state="expanded"
)
if "messages" not in st.session_state:
    st.session_state.messages = []

if "debug_messages" not in st.session_state:
    st.session_state.debug_messages = []

if "document_store" not in st.session_state:
    st.session_state.document_store = []

if "tools" not in st.session_state:
    st.session_state.tools = {
        "code_execution": True,
        "math_calculations": True,
        "plot_generation": True,
        "rag": False
    }

if "code_outputs" not in st.session_state:
    st.session_state.code_outputs = {}

if "imported_tools" not in st.session_state:
    st.session_state.imported_tools = {}

if "auto_install_packages" not in st.session_state:
    st.session_state.auto_install_packages = False

if "agent_logs" not in st.session_state:
    st.session_state.agent_logs = []

if "api_key" not in st.session_state:
    st.session_state.api_key = ""

if "model" not in st.session_state:
    st.session_state.model = "gemini-2.0-flash-exp"

if "agent_mode" not in st.session_state:
    st.session_state.agent_mode = "Advanced (Multi-Agent)"

if "debug_mode" not in st.session_state:
    st.session_state.debug_mode = False

if "current_question" not in st.session_state:
    st.session_state.current_question = None

def add_debug(message):
    """Add a timestamped debug message to the session state."""
    timestamp = time.strftime("%H:%M:%S")
    st.session_state.debug_messages.append(f"[{timestamp}] {message}")

def extract_key_points(content, max_points=3, max_length=80):
    """Extract key points from agent output for logging."""
    lines = content.split('\n')
    key_points = []

    for line in lines:
        line = line.strip()
        if (line.startswith(('1.', '2.', '3.', '-', '•', '* ', 'Task:', 'Research:', 'Code:')) or
            any(kw in line.lower() for kw in ['need to', 'should', 'important', 'key', 'required', 'necessary'])):
            if len(line) > max_length:
                line = line[:max_length] + "..."
            key_points.append(line)
            if len(key_points) >= max_points:
                break

    if not key_points and content:
        sentences = content.split('.')
        first_sentence = sentences[0].strip()
        if len(first_sentence) > max_length:
            first_sentence = first_sentence[:max_length] + "..."
        key_points.append(first_sentence)

    return key_points

def simple_agent(user_input, model, api_key):
    """Simple physics agent that directly calls Gemini."""
    from utils.gemini_api import call_gemini_api
    from utils.prompt_templates import PHYSICS_SYSTEM_PROMPT
    from utils.context_builder import build_context_for_simple_agent

    add_debug("Running simple agent")
    add_agent_log("system", "Simple agent processing query", add_debug)

    full_context = build_context_for_simple_agent(
        user_input, 
        st.session_state.messages, 
        st.session_state.tools,
        st.session_state.imported_tools,
        st.session_state.document_store
    )

    add_agent_log("system", "Context built, calling Gemini API", add_debug)

    start_time = time.time()
    response = call_gemini_api(PHYSICS_SYSTEM_PROMPT, full_context, model, api_key)
    end_time = time.time()

    add_agent_log("system", f"Received response from Gemini API in {end_time - start_time:.2f}s", add_debug)

    code_id = None
    if st.session_state.tools["code_execution"] and response["success"]:
        code_text = extract_python_code(response["content"])
        if code_text:
            add_agent_log("system", "Extracted Python code from response, executing...", add_debug)
            
            code_result = execute_python_code(
                code_text, 
                st.session_state.imported_tools,
                auto_install=st.session_state.auto_install_packages,
                add_debug=add_debug
            )

            code_id = str(uuid.uuid4())
            st.session_state.code_outputs[code_id] = code_result
            
            if code_result["error"]:
                add_debug(f"Code execution error: {code_result['error']}")
                add_agent_log("system", f"Code execution error: {code_result['error'][:100]}...", add_debug)
            else:
                add_agent_log("system", "Code executed successfully", add_debug)
                if code_result["plot"]:
                    add_agent_log("system", "Generated visualization plot", add_debug)

    response["debug_info"] = {
        "time_taken": end_time - start_time,
        "model": model,
        "tokens_estimated": len(full_context) // 4,  # Rough estimate
        "tools_used": [tool for tool, enabled in st.session_state.tools.items() if enabled],
        "imported_tools": list(st.session_state.imported_tools.keys()) if st.session_state.imported_tools else []
    }

    if code_id:
        response["code_id"] = code_id
    
    return response

def synthesize_response(user_input, manager_output, research_output, code_output, code_id, model, api_key):
    """Synthesize final response from all agent outputs."""
    from utils.gemini_api import call_gemini_api
    from utils.prompt_templates import MANAGER_SYSTEM_PROMPT

    add_debug("Synthesizing final response")

    code_execution_results = ""
    if code_id and code_id in st.session_state.code_outputs:
        code_output_data = st.session_state.code_outputs[code_id]
        if code_output_data["output"]:
            code_execution_results = f"\n\nCode execution output:\n```\n{code_output_data['output']}\n```"
        if code_output_data["error"]:
            code_execution_results += f"\n\nCode execution error:\n```\n{code_output_data['error']}\n```"
        if code_output_data["plot"]:
            code_execution_results += "\n\nA plot was generated and will be displayed to the user."
    
    synthesis_prompt = f"""Please synthesize the information from specialized agents to provide a comprehensive answer to the original query:
Original query: "{user_input}"

Research information:
{research_output["content"]}

Computational results:
{code_output["content"]}
{code_execution_results}

Please create a coherent, comprehensive response that integrates this information and directly answers the user's query.
Use markdown formatting for good readability, including headers, bullet points, and math equations where appropriate."""
    
    start_time = time.time()
    final_response = call_gemini_api(MANAGER_SYSTEM_PROMPT, synthesis_prompt, model, api_key)
    end_time = time.time()

    debug_info = {
        "synthesis_time": end_time - start_time,
        "manager_time": manager_output.get("debug_info", {}).get("time_taken", 0),
        "research_time": research_output.get("debug_info", {}).get("time_taken", 0),
        "code_time": code_output.get("debug_info", {}).get("time_taken", 0),
    }

    final_response["debug_info"] = debug_info

    if code_id:
        final_response["code_id"] = code_id

    add_debug("Multi-agent process completed")

    return final_response

def process_message(user_input):
    """Process user message using appropriate agent system."""
    api_key = st.session_state.api_key
    model = st.session_state.model
    agent_mode = st.session_state.agent_mode
    debug_mode = st.session_state.debug_mode

    if not api_key:
        st.error("Please enter your Google API key in the sidebar.")
        return

    st.session_state.messages.append({"role": "user", "content": user_input})

    with st.chat_message("user"):
        st.markdown(user_input)

    with st.status("Thinking...") as status:
        if agent_mode == "Simple (Single Agent)":
            status.update(label="Processing with single agent...")
            add_agent_log("system", f"Using simple agent mode for query: '{user_input[:50]}...'", add_debug)
            response = simple_agent(user_input, model, api_key)
        else:
            response = None
            add_agent_log("system", f"Starting multi-agent processing for query: '{user_input[:50]}...'", add_debug)

            try:
                status.update(label="Manager agent is planning approach...")
                add_agent_log("manager", "Planning approach to solve the query...", add_debug)
                time.sleep(0.5)

                status.update(label="Retrieving relevant physics information...")
                add_agent_log("rag", "Searching knowledge base for relevant information...", add_debug)
                time.sleep(0.5)

                status.update(label="Running simulations and calculations...")
                add_agent_log("code", "Preparing to run simulations and calculations...", add_debug)
                time.sleep(0.5)

                status.update(label="Synthesizing final answer...")

                add_agent_log("manager", "Starting detailed analysis of the query", add_debug)
                manager_output = manager_agent(
                    user_input, 
                    model, 
                    api_key, 
                    lambda msg: add_agent_log("manager", msg, add_debug),
                    st.session_state.messages
                )

                add_agent_log("manager", "Planning complete. Delegating tasks to specialized agents.", add_debug)
                manager_key_points = extract_key_points(manager_output["content"])
                for point in manager_key_points:
                    add_agent_log("manager", point, add_debug)

                add_agent_log("rag", "Beginning research process", add_debug)
                research_output = rag_agent(
                    user_input, 
                    manager_output["content"], 
                    st.session_state.document_store, 
                    model, 
                    api_key, 
                    lambda msg: add_agent_log("rag", msg, add_debug),
                    st.session_state.messages
                )

                add_agent_log("rag", "Research complete. Found relevant information.", add_debug)
                research_key_points = extract_key_points(research_output["content"])
                for point in research_key_points:
                    add_agent_log("rag", point, add_debug)
                
                code_id = None
                code_output = {"content": "Code execution disabled", "success": True}

                if st.session_state.tools["code_execution"] or st.session_state.tools["plot_generation"]:
                    add_agent_log("code", "Beginning code generation and execution", add_debug)
                    code_output, code_id = code_agent(
                        user_input, 
                        manager_output["content"], 
                        st.session_state.imported_tools, 
                        model, 
                        api_key, 
                        lambda msg: add_agent_log("code", msg, add_debug),
                        messages=st.session_state.messages
                    )

                    if code_id and code_id in st.session_state.code_outputs:
                        code_result = st.session_state.code_outputs[code_id]
                        if code_result["error"]:
                            add_agent_log("code", f"Execution error: {code_result['error'][:100]}...", add_debug)
                        else:
                            add_agent_log("code", "Code executed successfully.", add_debug)
                            if code_result["plot"]:
                                add_agent_log("code", "Generated visualization plot.", add_debug)
                    else:
                        add_agent_log("code", "Code generation complete.", add_debug)

                add_agent_log("system", "Synthesizing final response from all agents", add_debug)
                response = synthesize_response(
                    user_input,
                    manager_output,
                    research_output,
                    code_output,
                    code_id,
                    model,
                    api_key
                )

                status.update(label="Complete!", state="complete")
                add_agent_log("system", "Multi-agent processing complete.", add_debug)
            except Exception as e:
                add_debug(f"Error in multi-agent processing: {str(e)}")
                add_agent_log("system", f"Error: {str(e)}", add_debug)
                st.error(f"An error occurred: {str(e)}")
                status.update(label="Error occurred", state="error")
                return

    if not response:
        st.error("Failed to get a response from the AI. Please try again.")
        return

    with st.chat_message("assistant"):
        st.markdown(response["content"])

        if "code_id" in response and response["code_id"] in st.session_state.code_outputs:
            display_code_output(response["code_id"], st.session_state.code_outputs)

        if debug_mode and "debug_info" in response:
            with st.expander("Debug Info"):
                st.write(response["debug_info"])

    assistant_message = {
        "role": "assistant", 
        "content": response["content"],
        "debug_info": response.get("debug_info")
    }

    if "code_id" in response:
        assistant_message["code_id"] = response["code_id"]

    st.session_state.messages.append(assistant_message)

ensure_directories()

if len(st.session_state.document_store) == 0:
    load_pdfs_from_directory("./pdfs/", add_debug=add_debug)

if len(st.session_state.imported_tools) == 0:
    load_tools_from_directory("./tools/", add_debug=add_debug)

sidebar_result = render_sidebar()
if sidebar_result:
    api_key, model, agent_mode, debug_mode = sidebar_result
    st.session_state.api_key = api_key
    st.session_state.model = model
    st.session_state.agent_mode = agent_mode
    st.session_state.debug_mode = debug_mode

col1, col2 = st.columns([2, 1])

with col1:
    st.title("⚛️ Dr. NIMA")
    st.markdown("Nuclear Imaging with Multi-Agents")

    display_chat_messages(st.session_state.messages, st.session_state.code_outputs, st.session_state.debug_mode)

    st.markdown("### Try these example questions:")
        
    example_questions = [
        "How are GPDs, QCFs and CFFs related to each other? Show me equations and plots.",
        "For a toy problem involving 1-D QCFs, can you generate events and plot the histrograms?",
        "In 2D, what do the events from DIS, IDIS, SIDIS look like? Show me 3 2D histograms of the events."
    ]

    for i, question in enumerate(example_questions):
        button_key = f"example_{i}"
        if st.button(question, key=button_key):
            st.session_state.current_question = question
            st.rerun()

    if st.session_state.current_question:
        question = st.session_state.current_question
        st.session_state.current_question = None
        if st.session_state.api_key:
            process_message(question)
        else:
            st.error("Please enter your Google API key in the sidebar before using the example questions.")

    st.markdown("")

    user_input = st.chat_input("Ask about particle or nuclear physics...")
    if user_input:
        if st.session_state.api_key:
            process_message(user_input)
        else:
            st.error("Please enter your Google API key in the sidebar before sending messages.")

with col2:
    display_agent_logs()

    if st.session_state.debug_mode:
        with st.expander("Debug Messages", expanded=False):
            for msg in st.session_state.debug_messages:
                st.text(msg)

if __name__ == "__main__":
    add_agent_log("system", "Dr. NIMA Multi-Agent System initialized", add_debug)
    if st.session_state.document_store:
        add_agent_log("system", f"Loaded {len(st.session_state.document_store)} documents into knowledge base", add_debug)
    if st.session_state.imported_tools:
        add_agent_log("system", f"Loaded {len(st.session_state.imported_tools)} physics tools", add_debug)
