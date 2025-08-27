"""
Conversation Manager for RAG-powered Knowledge Base Chatbot
"""
from typing import List, Dict, Any, Tuple
from .retriever import Retriever
from .generator import Generator
from .knowledge_base import KnowledgeBase
import uuid

class ConversationManager:
    def __init__(self, knowledge_base: KnowledgeBase):
        """
        Initialize conversation manager
        
        Parameters:
        knowledge_base (KnowledgeBase): Knowledge base instance
        """
        self.knowledge_base = knowledge_base
        self.retriever = Retriever(knowledge_base)
        self.generator = Generator()
        self.conversations = {}  # Store conversations by session ID
    
    def create_session(self) -> str:
        """
        Create a new conversation session
        
        Returns:
        str: Session ID
        """
        session_id = str(uuid.uuid4())
        self.conversations[session_id] = {
            "history": [],
            "context": []
        }
        return session_id
    
    def get_session(self, session_id: str) -> Dict[str, Any]:
        """
        Get conversation session
        
        Parameters:
        session_id (str): Session ID
        
        Returns:
        dict: Conversation session data
        """
        return self.conversations.get(session_id, None)
    
    def process_message(self, session_id: str, message: str) -> Dict[str, Any]:
        """
        Process a user message and generate response
        
        Parameters:
        session_id (str): Session ID
        message (str): User message
        
        Returns:
        dict: Response with answer and citations
        """
        # Get session
        session = self.conversations.get(session_id)
        if not session:
            session_id = self.create_session()
            session = self.conversations[session_id]
        
        # Add user message to history
        session["history"].append({
            "role": "user",
            "content": message
        })
        
        # Retrieve relevant context
        context = self.retriever.retrieve_with_keyword_boost(message, k=5)
        session["context"].extend(context)
        
        # Generate response with citations
        response_data = self.generator.generate_with_citations(message, context, max_length=200)
        
        # Add assistant message to history
        session["history"].append({
            "role": "assistant",
            "content": response_data["response"],
            "citations": response_data["citations"]
        })
        
        return response_data
    
    def get_history(self, session_id: str) -> List[Dict[str, Any]]:
        """
        Get conversation history
        
        Parameters:
        session_id (str): Session ID
        
        Returns:
        list: Conversation history
        """
        session = self.conversations.get(session_id)
        return session["history"] if session else []
    
    def clear_history(self, session_id: str) -> None:
        """
        Clear conversation history
        
        Parameters:
        session_id (str): Session ID
        """
        session = self.conversations.get(session_id)
        if session:
            session["history"] = []
            session["context"] = []