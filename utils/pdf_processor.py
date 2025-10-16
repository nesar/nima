"""
PDF Processing Utilities

This module provides utilities for loading, processing, and managing PDF documents
in the knowledge base.
"""

import os
import glob
import time
import uuid
import tempfile
from typing import Dict, Any, List, Callable, Optional, BinaryIO

# Try to import PDF processing libraries
try:
    from PyPDF2 import PdfReader
except ImportError:
    import subprocess
    import sys
    subprocess.run([sys.executable, "-m", "pip", "install", "PyPDF2"])
    from PyPDF2 import PdfReader

def load_pdfs_from_directory(
    pdf_dir: str = "./pdfs/",
    add_debug: Optional[Callable[[str], None]] = None
) -> List[Dict[str, Any]]:
    """
    Load PDF files from a directory into the document store.
    
    Args:
        pdf_dir: Path to the PDF directory
        add_debug: Function to add debug messages
        
    Returns:
        List of loaded document info dictionaries
    """
    # Get session state from streamlit
    import streamlit as st
    
    # Log function for debugging if provided
    log = add_debug if add_debug else lambda x: None
    
    if not os.path.exists(pdf_dir):
        log(f"PDF directory not found: {pdf_dir}")
        return []
    
    pdf_files = glob.glob(os.path.join(pdf_dir, "*.pdf"))
    log(f"Found {len(pdf_files)} PDF files in {pdf_dir}")
    
    loaded_documents = []
    
    for pdf_path in pdf_files:
        try:
            pdf_filename = os.path.basename(pdf_path)
            
            # Skip if already in document store
            if any(d["name"] == pdf_filename for d in st.session_state.document_store):
                log(f"Skipping already loaded PDF: {pdf_filename}")
                continue
                
            log(f"Loading PDF: {pdf_filename}")
            
            # Process PDF
            pdf_reader = PdfReader(pdf_path)
            text_content = ""
            
            for page in pdf_reader.pages:
                text_content += page.extract_text() + "\n"
            
            # Store document
            doc_id = str(uuid.uuid4())
            doc_info = {
                "id": doc_id,
                "name": pdf_filename,
                "content": text_content,
                "type": "pdf",
                "pages": len(pdf_reader.pages),
                "added": time.strftime("%Y-%m-%d %H:%M:%S"),
                "source": "pre-loaded",
                "path": pdf_path
            }
            
            st.session_state.document_store.append(doc_info)
            loaded_documents.append(doc_info)
            
            # Enable RAG when documents are available
            st.session_state.tools["rag"] = True
            
        except Exception as e:
            log(f"Error loading PDF {pdf_path}: {str(e)}")
    
    return loaded_documents

def process_uploaded_pdf(
    uploaded_file: BinaryIO,
    add_debug: Optional[Callable[[str], None]] = None
) -> Optional[Dict[str, Any]]:
    """
    Process an uploaded PDF file and add it to the document store.
    
    Args:
        uploaded_file: Uploaded PDF file object
        add_debug: Function to add debug messages
        
    Returns:
        Document info dictionary if successful, None otherwise
    """
    # Get session state from streamlit
    import streamlit as st
    
    # Log function for debugging if provided
    log = add_debug if add_debug else lambda x: None
    
    # Save the uploaded file temporarily
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
        tmp_file.write(uploaded_file.getvalue())
        tmp_filepath = tmp_file.name
    
    try:
        # Process PDF
        pdf_reader = PdfReader(tmp_filepath)
        text_content = ""
        
        for page in pdf_reader.pages:
            text_content += page.extract_text() + "\n"
        
        # Store document
        doc_id = str(uuid.uuid4())
        doc_info = {
            "id": doc_id,
            "name": uploaded_file.name,
            "content": text_content,
            "type": "pdf",
            "pages": len(pdf_reader.pages),
            "added": time.strftime("%Y-%m-%d %H:%M:%S"),
            "source": "user-uploaded"
        }
        
        # Add to document store if not already present
        if not any(d["name"] == uploaded_file.name for d in st.session_state.document_store):
            st.session_state.document_store.append(doc_info)
            log(f"Document '{uploaded_file.name}' added to knowledge base!")
            
            # Enable RAG when documents are available
            st.session_state.tools["rag"] = True
            
            # Clean up
            os.unlink(tmp_filepath)
            
            return doc_info
        else:
            log(f"Document '{uploaded_file.name}' already exists in knowledge base.")
            os.unlink(tmp_filepath)
            return None
    
    except Exception as e:
        log(f"Error processing PDF: {str(e)}")
        if os.path.exists(tmp_filepath):
            os.unlink(tmp_filepath)
        return None

def remove_document(doc_id: str) -> bool:
    """
    Remove a document from the document store.
    
    Args:
        doc_id: ID of the document to remove
        
    Returns:
        True if successful, False otherwise
    """
    # Get session state from streamlit
    import streamlit as st
    
    # Find and remove the document
    for i, doc in enumerate(st.session_state.document_store):
        if doc["id"] == doc_id:
            st.session_state.document_store.pop(i)
            
            # Disable RAG if no documents
            if not st.session_state.document_store:
                st.session_state.tools["rag"] = False
            
            return True
    
    return False

def get_document_summary() -> str:
    """
    Get a summary of documents in the document store.
    
    Returns:
        Markdown string with document summary
    """
    # Get session state from streamlit
    import streamlit as st
    
    if not st.session_state.document_store:
        return "No documents in knowledge base."
    
    summary = "# Document Summary\n\n"
    
    # Group by source
    preloaded_docs = [d for d in st.session_state.document_store if d.get("source") == "pre-loaded"]
    user_docs = [d for d in st.session_state.document_store if d.get("source") != "pre-loaded"]
    
    if preloaded_docs:
        summary += "## Pre-loaded Documents\n\n"
        for doc in preloaded_docs:
            summary += f"- **{doc['name']}** ({doc.get('pages', '?')} pages)\n"
        summary += "\n"
    
    if user_docs:
        summary += "## User Uploaded Documents\n\n"
        for doc in user_docs:
            summary += f"- **{doc['name']}** ({doc.get('pages', '?')} pages)\n"
    
    return summary
