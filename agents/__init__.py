"""
Physics Multi-Agent System - Agents Package

This package contains the specialized agents for the physics multi-agent system:
- Manager Agent: Plans and coordinates the overall approach
- RAG Agent: Retrieves and analyzes document information
- Code Agent: Writes, executes, and debugs Python code
"""

from agents.manager_agent import manager_agent
from agents.rag_agent import rag_agent
from agents.code_agent import code_agent

__all__ = ['manager_agent', 'rag_agent', 'code_agent']
