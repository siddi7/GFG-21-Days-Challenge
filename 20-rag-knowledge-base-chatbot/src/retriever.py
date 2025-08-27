"""
Retriever Module for RAG-powered Knowledge Base Chatbot
"""
from typing import List, Dict, Any, Tuple
import numpy as np
from .knowledge_base import KnowledgeBase

class Retriever:
    def __init__(self, knowledge_base: KnowledgeBase):
        """
        Initialize retriever
        
        Parameters:
        knowledge_base (KnowledgeBase): Knowledge base instance
        """
        self.knowledge_base = knowledge_base
    
    def retrieve(self, query: str, k: int = 5, threshold: float = 0.2) -> List[Dict[str, Any]]:
        """
        Retrieve relevant documents for a query
        
        Parameters:
        query (str): Query text
        k (int): Number of documents to retrieve
        threshold (float): Minimum similarity threshold
        
        Returns:
        list: Retrieved documents
        """
        return self.knowledge_base.search(query, k=k, threshold=threshold)
    
    def retrieve_with_reranking(self, query: str, k: int = 10, final_k: int = 5) -> List[Dict[str, Any]]:
        """
        Retrieve documents and rerank them with a more sophisticated method
        
        Parameters:
        query (str): Query text
        k (int): Number of documents to initially retrieve
        final_k (int): Number of documents in final result
        
        Returns:
        list: Reranked documents
        """
        # Initial retrieval
        initial_results = self.knowledge_base.search(query, k=k, threshold=0.0)
        
        # Simple reranking by content length adjustment (shorter relevant content is better)
        reranked = []
        for result in initial_results:
            # Adjust score based on content length (favor concise relevant content)
            length_penalty = min(1.0, len(result['content']) / 500.0)
            adjusted_score = result['similarity'] / length_penalty
            result['adjusted_score'] = adjusted_score
            reranked.append(result)
        
        # Sort by adjusted score
        reranked.sort(key=lambda x: x['adjusted_score'], reverse=True)
        
        return reranked[:final_k]
    
    def retrieve_with_keyword_boost(self, query: str, k: int = 5) -> List[Dict[str, Any]]:
        """
        Retrieve documents with keyword matching boost
        
        Parameters:
        query (str): Query text
        k (int): Number of documents to retrieve
        
        Returns:
        list: Retrieved documents with keyword boost
        """
        # Get initial semantic results
        semantic_results = self.knowledge_base.search(query, k=k*2, threshold=0.0)
        
        # Extract keywords from query (simple approach)
        query_words = set(query.lower().split())
        
        # Boost scores based on keyword matching
        boosted_results = []
        for result in semantic_results:
            content_words = set(result['content'].lower().split())
            keyword_matches = len(query_words.intersection(content_words))
            keyword_score = keyword_matches / len(query_words) if query_words else 0
            
            # Combine semantic and keyword scores
            combined_score = 0.7 * result['similarity'] + 0.3 * keyword_score
            result['combined_score'] = combined_score
            result['keyword_matches'] = keyword_matches
            
            boosted_results.append(result)
        
        # Sort by combined score
        boosted_results.sort(key=lambda x: x['combined_score'], reverse=True)
        
        return boosted_results[:k]