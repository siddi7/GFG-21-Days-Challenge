"""
Answer Synthesizer Module for Intelligent Search Engine
"""
from typing import List, Dict, Any, Tuple
import re
from collections import Counter

class AnswerSynthesizer:
    def __init__(self):
        """Initialize answer synthesizer"""
        pass
    
    def synthesize_answer(self, query: str, search_results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Synthesize answer from search results
        
        Parameters:
        query (str): Original query
        search_results (list): Search results
        
        Returns:
        dict: Synthesized answer with supporting evidence
        """
        if not search_results:
            return {
                'answer': "I couldn't find relevant information to answer your question.",
                'confidence': 0.0,
                'evidence': [],
                'sources': []
            }
        
        # Extract candidate answers from results
        candidate_answers = self._extract_candidate_answers(query, search_results)
        
        # Rank answers
        ranked_answers = self._rank_answers(candidate_answers)
        
        # Select best answer
        if ranked_answers:
            best_answer = ranked_answers[0]
            return {
                'answer': best_answer['text'],
                'confidence': best_answer['score'],
                'evidence': best_answer['evidence'],
                'sources': best_answer['sources']
            }
        else:
            # Fallback to extractive answer
            return self._extractive_answer(query, search_results)
    
    def _extract_candidate_answers(self, query: str, search_results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Extract candidate answers from search results
        
        Parameters:
        query (str): Original query
        search_results (list): Search results
        
        Returns:
        list: Candidate answers
        """
        candidates = []
        
        # Identify question type
        question_type = self._identify_question_type(query)
        
        for result in search_results:
            content = result.get('content', '')
            score = result.get('score', 0)
            doc_id = result.get('id', '')
            
            # Extract potential answers based on question type
            if question_type == 'factoid':
                # Look for factual statements
                factual_statements = self._extract_factual_statements(content)
                for statement in factual_statements:
                    candidates.append({
                        'text': statement,
                        'score': score * 0.8,  # Slightly reduce score
                        'evidence': [content],
                        'sources': [doc_id]
                    })
            elif question_type == 'list':
                # Look for lists or enumerations
                lists = self._extract_lists(content)
                for item_list in lists:
                    candidates.append({
                        'text': '; '.join(item_list),
                        'score': score * 0.7,
                        'evidence': [content],
                        'sources': [doc_id]
                    })
            else:
                # Extract sentences that might contain answers
                sentences = self._split_into_sentences(content)
                relevant_sentences = self._find_relevant_sentences(query, sentences)
                
                for sentence in relevant_sentences:
                    candidates.append({
                        'text': sentence,
                        'score': score * 0.9,
                        'evidence': [content],
                        'sources': [doc_id]
                    })
        
        return candidates
    
    def _identify_question_type(self, query: str) -> str:
        """
        Identify the type of question
        
        Parameters:
        query (str): Query text
        
        Returns:
        str: Question type
        """
        query_lower = query.lower()
        
        # Factoid questions (who, what, where, when)
        if any(word in query_lower for word in ['who', 'what', 'where', 'when']):
            return 'factoid'
        
        # List questions (list, name, give me)
        if any(word in query_lower for word in ['list', 'name', 'give me']):
            return 'list'
        
        # Yes/no questions
        if query_lower.startswith('is') or query_lower.startswith('does'):
            return 'yesno'
        
        # Definition questions
        if any(word in query_lower for word in ['define', 'meaning of', 'what is']):
            return 'definition'
        
        return 'general'
    
    def _extract_factual_statements(self, text: str) -> List[str]:
        """
        Extract factual statements from text
        
        Parameters:
        text (str): Input text
        
        Returns:
        list: Factual statements
        """
        # Look for patterns like "X is Y" or "X are Y"
        factual_patterns = [
            r'\b[A-Z][^.]*? is [^.]*\.',  # Proper noun is something
            r'\b[A-Z][^.]*? are [^.]*\.',  # Proper noun are something
            r'\b[A-Z][^.]*? was [^.]*\.',  # Proper noun was something
            r'\b[A-Z][^.]*? were [^.]*\.'   # Proper noun were something
        ]
        
        statements = []
        for pattern in factual_patterns:
            matches = re.findall(pattern, text)
            statements.extend(matches)
        
        return statements[:3]  # Limit to top 3
    
    def _extract_lists(self, text: str) -> List[List[str]]:
        """
        Extract lists from text
        
        Parameters:
        text (str): Input text
        
        Returns:
        list: Lists of items
        """
        # Look for numbered or bulleted lists
        list_patterns = [
            r'\d+\.\s+([^\n]+)',  # Numbered list
            r'[*\-]\s+([^\n]+)',  # Bulleted list
            r'\b\d+\)\s+([^\n]+)'  # Numbered list with parenthesis
        ]
        
        lists = []
        for pattern in list_patterns:
            matches = re.findall(pattern, text)
            if matches:
                lists.append(matches[:5])  # Limit to 5 items
        
        return lists
    
    def _split_into_sentences(self, text: str) -> List[str]:
        """
        Split text into sentences
        
        Parameters:
        text (str): Input text
        
        Returns:
        list: Sentences
        """
        # Simple sentence splitting
        sentences = re.split(r'[.!?]+', text)
        return [s.strip() for s in sentences if s.strip()]
    
    def _find_relevant_sentences(self, query: str, sentences: List[str]) -> List[str]:
        """
        Find sentences relevant to query
        
        Parameters:
        query (str): Query text
        sentences (list): Sentences to search
        
        Returns:
        list: Relevant sentences
        """
        query_words = set(query.lower().split())
        relevant = []
        
        for sentence in sentences:
            sentence_words = set(sentence.lower().split())
            overlap = len(query_words.intersection(sentence_words))
            
            # If significant overlap, consider relevant
            if overlap > len(query_words) * 0.3:
                relevant.append(sentence)
        
        return relevant[:3]  # Limit to top 3
    
    def _rank_answers(self, candidates: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Rank candidate answers
        
        Parameters:
        candidates (list): Candidate answers
        
        Returns:
        list: Ranked answers
        """
        # Sort by score
        ranked = sorted(candidates, key=lambda x: x['score'], reverse=True)
        return ranked[:5]  # Top 5 answers
    
    def _extractive_answer(self, query: str, search_results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Create extractive answer (direct snippet from results)
        
        Parameters:
        query (str): Original query
        search_results (list): Search results
        
        Returns:
        dict: Extractive answer
        """
        if not search_results:
            return {
                'answer': "I couldn't find relevant information to answer your question.",
                'confidence': 0.0,
                'evidence': [],
                'sources': []
            }
        
        # Use the highest scoring result
        best_result = search_results[0]
        content = best_result.get('content', '')
        
        # Extract first few sentences as answer
        sentences = self._split_into_sentences(content)
        answer_text = ' '.join(sentences[:2])  # First 2 sentences
        
        return {
            'answer': answer_text,
            'confidence': best_result.get('score', 0) * 0.7,  # Reduced confidence for extractive
            'evidence': [content],
            'sources': [best_result.get('id', '')]
        }
    
    def generate_summary(self, documents: List[Dict[str, Any]], max_length: int = 200) -> str:
        """
        Generate summary of documents
        
        Parameters:
        documents (list): Documents to summarize
        max_length (int): Maximum summary length
        
        Returns:
        str: Generated summary
        """
        if not documents:
            return "No documents to summarize."
        
        # Combine content from top documents
        combined_content = ' '.join([doc.get('content', '') for doc in documents[:3]])
        
        # Extract key sentences
        sentences = self._split_into_sentences(combined_content)
        
        # Simple extractive summarization: take first few sentences
        summary_sentences = sentences[:3]  # First 3 sentences
        summary = ' '.join(summary_sentences)
        
        # Truncate if too long
        if len(summary) > max_length:
            summary = summary[:max_length-3] + "..."
        
        return summary

class EvidenceRanker:
    def __init__(self):
        """Initialize evidence ranker"""
        pass
    
    def rank_evidence(self, query: str, evidence_list: List[str]) -> List[Tuple[str, float]]:
        """
        Rank evidence based on relevance to query
        
        Parameters:
        query (str): Query text
        evidence_list (list): List of evidence texts
        
        Returns:
        list: Ranked evidence with scores
        """
        query_words = set(query.lower().split())
        ranked_evidence = []
        
        for evidence in evidence_list:
            evidence_words = set(evidence.lower().split())
            overlap = len(query_words.intersection(evidence_words))
            
            # Calculate relevance score
            if len(evidence_words) > 0:
                score = overlap / len(evidence_words)
            else:
                score = 0.0
            
            ranked_evidence.append((evidence, score))
        
        # Sort by score
        ranked_evidence.sort(key=lambda x: x[1], reverse=True)
        return ranked_evidence

# Example usage
if __name__ == "__main__":
    # Create answer synthesizer
    synthesizer = AnswerSynthesizer()
    
    # Test query
    query = "What is the capital of France?"
    
    # Sample search results
    search_results = [
        {
            'id': 'doc1',
            'content': 'France is a country in Western Europe. The capital of France is Paris. Paris is known for the Eiffel Tower.',
            'score': 0.95
        },
        {
            'id': 'doc2',
            'content': 'Paris is the largest city in France and serves as the country\'s capital. It is located in the north-central part of France.',
            'score': 0.88
        },
        {
            'id': 'doc3',
            'content': 'The Eiffel Tower is a famous landmark in Paris, which is the capital city of France. France is known for its culture and cuisine.',
            'score': 0.82
        }
    ]
    
    # Synthesize answer
    answer = synthesizer.synthesize_answer(query, search_results)
    
    print(f"Query: {query}")
    print(f"Answer: {answer['answer']}")
    print(f"Confidence: {answer['confidence']:.3f}")
    print(f"Sources: {answer['sources']}")
    
    # Test summary generation
    documents = [
        {'content': 'Machine learning is a subset of artificial intelligence that focuses on algorithms that can learn from data. It has applications in many fields including computer vision, natural language processing, and robotics.'},
        {'content': 'Deep learning is a subfield of machine learning that uses neural networks with multiple layers. It has achieved remarkable success in image recognition, speech recognition, and game playing.'},
        {'content': 'Natural language processing enables computers to understand and generate human language. Applications include machine translation, sentiment analysis, and chatbots.'}
    ]
    
    summary = synthesizer.generate_summary(documents)
    print(f"\nSummary: {summary}")