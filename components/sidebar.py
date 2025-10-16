"""
Streamlit Sidebar Component

This module provides the sidebar UI for the Streamlit application.
"""

import os
import streamlit as st
from typing import Tuple
from utils.pdf_processor import process_uploaded_pdf

def render_sidebar() -> Tuple[str, str, str, bool]:
    """
    Render the sidebar UI elements.
    
    Returns:
        Tuple of (api_key, model, agent_mode, debug_mode)
    """
    with st.sidebar:
        st.title("⚛️ Configuration")
        
        api_key = st.text_input("Google API Key", type="password")
        if api_key:
            os.environ["GOOGLE_API_KEY"] = api_key
            st.success("API Key set successfully!")
        else:
            st.warning("Please enter your Google API key to proceed.")
        
        if st.session_state.imported_tools:
            with st.expander("📦 Loaded Tools"):
                for tool_name, tool_info in st.session_state.imported_tools.items():
                    st.write(f"**{tool_name}**: {len(tool_info['functions'])} functions")

        model = st.selectbox(
            "Select Gemini Model",
            ["gemini-2.0-flash-exp", "gemini-2.0-flash-thinking-exp-1219"],
            index=0
        )

        st.subheader("Agent Mode")
        agent_mode = st.radio(
            "Choose agent mode",
            ["Simple (Single Agent)", "Advanced (Multi-Agent)"],
            index=1
        )

        debug_mode = st.checkbox("Debug Mode", value=True)

        st.markdown("---")

        tab1, tab2 = st.tabs(["📚 Knowledge Base", "🧰 Tools"])
        
        with tab1:
            render_knowledge_base_tab()
            
        with tab2:
            render_tools_tab()

        st.markdown("---")

        if debug_mode and st.session_state.debug_messages:
            with st.expander("Debug Log", expanded=False):
                for msg in st.session_state.debug_messages:
                    st.text(msg)

        if debug_mode and st.session_state.debug_messages:
            if st.button("Clear Debug Log"):
                st.session_state.debug_messages = []
                st.rerun()

        if st.button("Reset Conversation"):
            st.session_state.messages = []
            st.session_state.code_outputs = {}
            st.rerun()
        
        st.markdown("---")
        render_package_settings()
    
    return api_key, model, agent_mode, debug_mode

def render_knowledge_base_tab():
    """Render the Knowledge Base tab in the sidebar."""
    st.subheader("Upload PDF Documents")
    
    # Show loaded pdfs count
    preloaded_count = sum(1 for doc in st.session_state.document_store if doc.get("source") == "pre-loaded")
    if preloaded_count > 0:
        st.success(f"{preloaded_count} PDFs pre-loaded from ./pdfs/ directory")
        
    uploaded_file = st.file_uploader("Choose a PDF file", type="pdf")
    
    if uploaded_file is not None:
        # Process the uploaded PDF
        doc_info = process_uploaded_pdf(uploaded_file, add_debug=lambda msg: st.session_state.debug_messages.append(msg))
        
        if doc_info:
            st.success(f"Document '{uploaded_file.name}' added to knowledge base!")
        else:
            st.info(f"Document '{uploaded_file.name}' already exists in knowledge base.")
    
    # Display current documents
    if st.session_state.document_store:
        st.subheader("Current Documents")
        
        # Group by source
        preloaded_docs = [d for d in st.session_state.document_store if d.get("source") == "pre-loaded"]
        user_docs = [d for d in st.session_state.document_store if d.get("source") != "pre-loaded"]
        
        if preloaded_docs:
            st.write("**Pre-loaded Documents:**")
            for doc in preloaded_docs:
                st.text(f"• {doc['name']} ({doc.get('pages', '?')} pages)")
        
        if user_docs:
            st.write("**User Uploaded Documents:**")
            for doc in user_docs:
                col1, col2 = st.columns([3, 1])
                with col1:
                    st.text(doc["name"])
                with col2:
                    if st.button("Remove", key=f"remove_{doc['id']}"):
                        # Remove document
                        st.session_state.document_store = [d for d in st.session_state.document_store if d["id"] != doc["id"]]
                        # Disable RAG if no documents
                        if not st.session_state.document_store:
                            st.session_state.tools["rag"] = False
                        st.rerun()

def render_tools_tab():
    """Render the Tools tab in the sidebar."""
    st.subheader("Available Tools")
    
    # Show loaded tools
    if st.session_state.imported_tools:
        st.success(f"{len(st.session_state.imported_tools)} Python tools loaded from ./tools/ directory")
        
        # List available functions
        with st.expander("Available Physics Functions"):
            for tool_name, tool_info in st.session_state.imported_tools.items():
                st.write(f"**{tool_name}**:")
                for func_name in tool_info["functions"]:
                    st.write(f"• {func_name}")
                    
    # Tool toggles
    st.session_state.tools["code_execution"] = st.checkbox(
        "Code Execution", 
        value=st.session_state.tools["code_execution"],
        help="Run Python code to perform calculations and simulations"
    )
    
    st.session_state.tools["math_calculations"] = st.checkbox(
        "Mathematical Calculations", 
        value=st.session_state.tools["math_calculations"],
        help="Perform advanced mathematical calculations"
    )
    
    st.session_state.tools["plot_generation"] = st.checkbox(
        "Plot Generation", 
        value=st.session_state.tools["plot_generation"],
        help="Generate visualizations and plots"
    )
    
    rag_enabled = st.checkbox(
        "Knowledge Base (RAG)", 
        value=st.session_state.tools["rag"],
        help="Use uploaded documents for context",
        disabled=len(st.session_state.document_store) == 0
    )
    
    if not st.session_state.document_store and rag_enabled:
        st.warning("Please upload documents to use the Knowledge Base tool.")
    else:
        st.session_state.tools["rag"] = rag_enabled

def render_package_settings():
    """Render package installation settings in the sidebar."""
    st.subheader("Package Settings")
    
    # Initialize package installation setting if not exists
    if "auto_install_packages" not in st.session_state:
        st.session_state.auto_install_packages = False
    
    # Package installation toggle
    auto_install = st.checkbox(
        "Auto-install required packages", 
        value=st.session_state.auto_install_packages,
        help="Automatically install missing Python packages required by the code"
    )
    
    # Update setting if changed
    if auto_install != st.session_state.auto_install_packages:
        st.session_state.auto_install_packages = auto_install
        
        if auto_install:
            st.success("Auto-installation of packages is now enabled.")
        else:
            st.info("Auto-installation of packages is now disabled.")
    
    # Show warning about security
    if auto_install:
        st.warning("""
        ⚠️ **Security Warning**: Automatically installing packages can pose security risks. 
        Only enable this feature in trusted environments with code you trust.
        """)
    
    # Package whitelist
    if auto_install:
        with st.expander("Package Whitelist"):
            if "package_whitelist" not in st.session_state:
                st.session_state.package_whitelist = ["tensorflow", "scikit-learn", "torch", "transformers", "sympy"]
            
            whitelist_text = st.text_area(
                "Enter allowed packages (one per line)", 
                value="\n".join(st.session_state.package_whitelist)
            )
            
            if st.button("Update Whitelist"):
                whitelist = [pkg.strip() for pkg in whitelist_text.split("\n") if pkg.strip()]
                st.session_state.package_whitelist = whitelist
                st.success(f"Updated whitelist with {len(whitelist)} packages")
            
            st.info("Only packages in this list will be automatically installed if required.")
    
    # Manual package installation
    with st.expander("Manual Package Installation"):
        package_name = st.text_input("Package name to install", key="manual_package")
        
        if st.button("Install Package"):
            if package_name:
                with st.spinner(f"Installing {package_name}..."):
                    import subprocess
                    import sys
                    
                    try:
                        subprocess.check_call([sys.executable, "-m", "pip", "install", package_name])
                        st.success(f"Successfully installed {package_name}")
                    except Exception as e:
                        st.error(f"Failed to install {package_name}: {str(e)}")
            else:
                st.warning("Please enter a package name")
