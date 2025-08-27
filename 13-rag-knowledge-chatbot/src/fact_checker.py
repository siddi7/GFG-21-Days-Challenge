"""
Fact Checker Module for RAG-powered Knowledge Base Chatbot
"""
from typing import List, Dict, Any, Tuple
import re

class FactChecker:
    def __init__(self):
        """Initialize fact checker"""
        pass
    
    def check_facts(self, response: str, context: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Check facts in response against context
        
        Parameters:
        response (str): Generated response
        context (list): Context documents
        
        Returns:
        dict: Fact checking results
        """
        # Extract claims from response (simplified approach)
        claims = self._extract_claims(response)
        
        # Check each claim against context
        fact_check_results = []
        for claim in claims:
            verification = self._verify_claim(claim, context)
            fact_check_results.append({
                "claim": claim,
                "verified": verification["verified"],
                "confidence": verification["confidence"],
                "evidence": verification["evidence"]
            })
        
        # Overall fact score
        if fact_check_results:
            fact_score = sum([result["confidence"] for result in fact_check_results]) / len(fact_check_results)
        else:
            fact_score = 1.0  # No claims to verify
        
        return {
            "fact_score": fact_score,
            "claims": fact_check_results
        }
    
    def _extract_claims(self, text: str) -> List[str]:
        """
        Extract factual claims from text
        
        Parameters:
        text (str): Text to extract claims from
        
        Returns:
        list: Extracted claims
        """
        # Simple approach: split by periods and filter for statements with facts
        sentences = text.split('.')
        claims = []
        
        for sentence in sentences:
            sentence = sentence.strip()
            if sentence and self._is_factual_statement(sentence):
                claims.append(sentence)
        
        return claims
    
    def _is_factual_statement(self, sentence: str) -> bool:
        """
        Check if sentence is a factual statement
        
        Parameters:
        sentence (str): Sentence to check
        
        Returns:
        bool: True if factual statement
        """
        # Simple heuristic: contains numbers, specific terms, or verbs like "is", "was", "has"
        factual_indicators = [
            r'\d+',  # Numbers
            r'\b(is|was|were|are|have|has|had)\b',  # Copula verbs
            r'\b(known|called|named|located|found)\b',  # Factual verbs
        ]
        
        return any(re.search(indicator, sentence.lower()) for indicator in factual_indicators)
    
    def _verify_claim(self, claim: str, context: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Verify a claim against context
        
        Parameters:
        claim (str): Claim to verify
        context (list): Context documents
        
        Returns:
        dict: Verification results
        """
        # Simple approach: check if claim terms appear in context
        claim_words = set(claim.lower().split())
        max_overlap = 0
        best_evidence = None
        
        for doc in context:
            doc_words = set(doc['content'].lower().split())
            overlap = len(claim_words.intersection(doc_words))
            
            if overlap > max_overlap:
                max_overlap = overlap
                best_evidence = doc['content'][:200]  # First 200 chars as evidence
        
        # Calculate confidence based on overlap
        total_words = len(claim_words)
        confidence = min(1.0, max_overlap / total_words) if total_words > 0 else 0.0
        
        # Consider verified if confidence > 0.3
        verified = confidence > 0.3
        
        return {
            "verified": verified,
            "confidence": confidence,
            "evidence": best_evidence
        }