"""
Agent Logs Component

This module provides UI components for displaying agent logs and communications.
"""

import streamlit as st
from typing import Dict, Any, List, Callable, Optional
import time
import pandas as pd
import json
from streamlit.delta_generator import DeltaGenerator

def display_agent_logs() -> None:
    """
    Display agent logs in a separate container with enhanced styling.
    """
    if "agent_logs" not in st.session_state:
        st.session_state.agent_logs = []
    
    # Apply custom CSS for agent logs
    st.markdown("""
    <style>
    .agent-log-container {
        border-radius: 5px;
        margin-bottom: 10px;
        padding: 8px 12px;
        border-left-width: 4px;
        border-left-style: solid;
        width: 100%;
        overflow-wrap: break-word;
        word-wrap: break-word;
        word-break: break-word;
    }
    
    .agent-log-manager {
        background-color: #e3f2fd;
        border-left-color: #2196f3;
    }
    
    .agent-log-rag {
        background-color: #e8f5e9;
        border-left-color: #4caf50;
    }
    
    .agent-log-code {
        background-color: #f3e5f5;
        border-left-color: #9c27b0;
    }
    
    .agent-log-system {
        background-color: #fff3e0;
        border-left-color: #ff9800;
    }
    
    .agent-log-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 5px;
    }
    
    .agent-log-name {
        font-weight: bold;
    }
    
    .agent-log-time {
        font-size: 0.8em;
        color: #757575;
    }
    
    .agent-log-content {
        margin-left: 10px;
        word-wrap: break-word;
        white-space: normal;
        overflow-wrap: break-word;
    }
    
    .agent-logs-sticky {
        overflow-y: auto;
        max-height: 70vh;
        padding-right: 10px;
    }
    </style>
    """, unsafe_allow_html=True)
    
    # Create container with title and controls
    st.markdown("### 🤖 Agent Communications")
    
    # Add filters for log types
    filter_col1, filter_col2 = st.columns([1, 1])
    
    with filter_col1:
        # Initialize filter state if not exists
        if "log_filter" not in st.session_state:
            st.session_state.log_filter = "all"
        
        selected_filter = st.radio(
            "Filter logs by agent:",
            ["All", "Manager", "Research", "Code", "System"],
            horizontal=True,
            label_visibility="collapsed"
        )
        
        # Convert to lowercase for filtering
        st.session_state.log_filter = selected_filter.lower() if selected_filter != "All" else "all"
        
    with filter_col2:
        # Clear logs button
        if st.session_state.agent_logs:
            if st.button("Clear Logs", key="clear_agent_logs"):
                st.session_state.agent_logs = []
                st.rerun()
    
    # Create a placeholder for real-time updates
    logs_placeholder = st.empty()
    
    # Options for download
    if st.session_state.agent_logs:
        with st.expander("Export Logs", expanded=False):
            # Create a DataFrame from logs
            logs_df = pd.DataFrame([
                {
                    "timestamp": log["timestamp"], 
                    "agent": log["agent_type"], 
                    "message": log["message"]
                } 
                for log in st.session_state.agent_logs
            ])
            
            col1, col2 = st.columns(2)
            
            with col1:
                # Download as CSV
                csv = logs_df.to_csv(index=False)
                st.download_button(
                    label="Download CSV",
                    data=csv,
                    file_name="agent_logs.csv",
                    mime="text/csv",
                )
            
            with col2:
                # Download as JSON
                json_data = json.dumps([dict(log) for log in st.session_state.agent_logs], indent=2)
                st.download_button(
                    label="Download JSON",
                    data=json_data,
                    file_name="agent_logs.json",
                    mime="application/json",
                )
    
    # Display filtered logs
    with logs_placeholder.container():
        display_filtered_logs(st.session_state.agent_logs, st.session_state.log_filter)

def display_filtered_logs(logs: List[Dict[str, Any]], filter_type: str = "all") -> None:
    """
    Display filtered logs with enhanced styling.
    
    Args:
        logs: List of log entries
        filter_type: Type of logs to display (all, manager, rag, code, system)
    """
    if not logs:
        st.info("No agent communications yet. Start a conversation to see agents in action.")
        return
    
    # Filter logs if needed
    if filter_type != "all":
        filtered_logs = [log for log in logs if log["agent_type"].lower() == filter_type]
    else:
        filtered_logs = logs
    
    if not filtered_logs:
        st.info(f"No {filter_type} agent logs found.")
        return
    
    # Create a scrollable container for logs
    st.markdown('<div class="agent-logs-sticky">', unsafe_allow_html=True)
    
    # Display each log entry with enhanced styling
    for log in filtered_logs:
        agent_type = log.get("agent_type", "system").lower()
        timestamp = log.get("timestamp", "")
        message = log.get("message", "")
        
        # Map agent type to CSS class and emoji
        agent_class = f"agent-log-{agent_type}"
        
        if agent_type == "manager":
            emoji = "🧠"
            agent_name = "MANAGER"
        elif agent_type == "rag":
            emoji = "📚"
            agent_name = "RESEARCH"
        elif agent_type == "code":
            emoji = "💻"
            agent_name = "CODE"
        else:
            emoji = "🔄"
            agent_name = "SYSTEM"
        
        # Create styled log entry
        st.markdown(f"""
        <div class="agent-log-container {agent_class}">
            <div class="agent-log-header">
                <div class="agent-log-name">{emoji} {agent_name}</div>
                <div class="agent-log-time">{timestamp}</div>
            </div>
            <div class="agent-log-content">{message}</div>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown('</div>', unsafe_allow_html=True)

def add_agent_log(agent_type: str, message: str, add_debug: Callable[[str], None] = None) -> None:
    """
    Add a new agent log entry.
    
    Args:
        agent_type: Type of agent (manager, rag, code)
        message: Log message
        add_debug: Optional debug function to also log to debug
    """
    if "agent_logs" not in st.session_state:
        st.session_state.agent_logs = []
    
    timestamp = time.strftime("%H:%M:%S")
    
    log_entry = {
        "agent_type": agent_type,
        "timestamp": timestamp,
        "message": message
    }
    
    st.session_state.agent_logs.append(log_entry)
    
    # Also add to debug logs if function provided
    if add_debug:
        add_debug(f"[{agent_type.upper()}] {message}")
