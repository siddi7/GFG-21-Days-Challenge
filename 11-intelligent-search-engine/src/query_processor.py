"""
Query Processor Module for Intelligent Search Engine
"""
import re
from typing import Dict, List, Any, Tuple
from transformers import pipeline
import numpy as np

class QueryProcessor:
    def __init__(self):
        """Initialize query processor"""
        # Initialize NLP pipelines
        try:
            self.intent_classifier = pipeline("text-classification", 
                                            model="facebook/bart-large-mnli",
                                            candidate_labels=["question", "statement", "command"])
            self.ner_pipeline = pipeline("ner", 
                                       model="dbmdz/bert-large-cased-finetuned-conll03-english",
                                       aggregation_strategy="simple")
        except Exception as e:
            print(f"Warning: Could not load NLP models: {e}")
            self.intent_classifier = None
            self.ner_pipeline = None
    
    def preprocess_query(self, query: str) -> str:
        """
        Preprocess query text
        
        Parameters:
        query (str): Raw query
        
        Returns:
        str: Preprocessed query
        """
        # Convert to lowercase
        query = query.lower()
        
        # Remove extra whitespace
        query = re.sub(r'\s+', ' ', query).strip()
        
        # Remove punctuation (except question marks which might indicate intent)
        query = re.sub(r'[^\w\s?]', '', query)
        
        return query
    
    def classify_intent(self, query: str) -> Dict[str, Any]:
        """
        Classify query intent
        
        Parameters:
        query (str): Query text
        
        Returns:
        dict: Intent classification results
        """
        if not self.intent_classifier:
            # Fallback classification
            if '?' in query:
                return {'label': 'question', 'score': 0.8}
            elif any(word in query.lower() for word in ['find', 'search', 'look']):
                return {'label': 'command', 'score': 0.7}
            else:
                return {'label': 'statement', 'score': 0.6}
        
        try:
            result = self.intent_classifier(query)
            return {
                'label': result['labels'][0],
                'score': result['scores'][0]
            }
        except Exception as e:
            print(f"Intent classification error: {e}")
            return {'label': 'unknown', 'score': 0.0}
    
    def extract_entities(self, query: str) -> List[Dict[str, Any]]:
        """
        Extract named entities from query
        
        Parameters:
        query (str): Query text
        
        Returns:
        list: List of extracted entities
        """
        if not self.ner_pipeline:
            # Fallback entity extraction
            # Simple regex-based extraction
            entities = []
            
            # Extract potential person names (capitalized words)
            name_pattern = r'\b[A-Z][a-z]+ [A-Z][a-z]+\b'
            names = re.findall(name_pattern, query)
            for name in names:
                entities.append({
                    'entity': name,
                    'label': 'PERSON',
                    'score': 0.7
                })
            
            # Extract potential locations
            location_keywords = ['paris', 'london', 'new york', 'tokyo', 'berlin']
            for keyword in location_keywords:
                if keyword in query.lower():
                    entities.append({
                        'entity': keyword.title(),
                        'label': 'LOCATION',
                        'score': 0.8
                    })
            
            # Extract potential organizations
            org_keywords = ['google', 'microsoft', 'apple', 'amazon', 'facebook']
            for keyword in org_keywords:
                if keyword in query.lower():
                    entities.append({
                        'entity': keyword.title(),
                        'label': 'ORG',
                        'score': 0.8
                    })
            
            return entities
        
        try:
            entities = self.ner_pipeline(query)
            return entities
        except Exception as e:
            print(f"Entity extraction error: {e}")
            return []
    
    def expand_query(self, query: str, entities: List[Dict[str, Any]]) -> List[str]:
        """
        Expand query with synonyms and related terms
        
        Parameters:
        query (str): Original query
        entities (list): Extracted entities
        
        Returns:
        list: List of expanded queries
        """
        expanded_queries = [query]
        
        # Add entity-based expansions
        for entity in entities:
            entity_text = entity['entity'].lower()
            entity_label = entity['label']
            
            # Add synonyms based on entity type
            if entity_label == 'PERSON':
                expanded_queries.append(f"who is {entity_text}")
                expanded_queries.append(f"information about {entity_text}")
            elif entity_label == 'LOCATION':
                expanded_queries.append(f"where is {entity_text}")
                expanded_queries.append(f"{entity_text} geography")
            elif entity_label == 'ORG':
                expanded_queries.append(f"what is {entity_text}")
                expanded_queries.append(f"{entity_text} company")
        
        # Add common question expansions
        question_words = ['what', 'who', 'where', 'when', 'why', 'how']
        if not any(query.lower().startswith(word) for word in question_words):
            # Add "what is" prefix for non-questions
            expanded_queries.append(f"what is {query}")
        
        return list(set(expanded_queries))  # Remove duplicates

class QueryRewriter:
    def __init__(self):
        """Initialize query rewriter"""
        pass
    
    def rewrite_for_clarity(self, query: str) -> str:
        """
        Rewrite query for better clarity
        
        Parameters:
        query (str): Original query
        
        Returns:
        str: Rewritten query
        """
        # Common abbreviations expansion
        abbreviations = {
            'usa': 'United States of America',
            'uk': 'United Kingdom',
            'eu': 'European Union',
            'ai': 'Artificial Intelligence',
            'ml': 'Machine Learning',
            'dl': 'Deep Learning',
            'nlp': 'Natural Language Processing',
            'cv': 'Computer Vision'
        }
        
        rewritten = query.lower()
        for abbr, full_form in abbreviations.items():
            rewritten = rewritten.replace(abbr, full_form)
        
        return rewritten
    
    def remove_stopwords(self, query: str) -> str:
        """
        Remove common stopwords that don't add meaning
        
        Parameters:
        query (str): Original query
        
        Returns:
        str: Query with stopwords removed
        """
        stopwords = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by'}
        
        words = query.split()
        filtered_words = [word for word in words if word.lower() not in stopwords]
        
        return ' '.join(filtered_words)
    
    def normalize_entities(self, query: str, entities: List[Dict[str, Any]]) -> str:
        """
        Normalize entity mentions in query
        
        Parameters:
        query (str): Original query
        entities (list): Extracted entities
        
        Returns:
        str: Query with normalized entities
        """
        normalized = query
        
        # Sort entities by length (longest first) to avoid partial replacements
        sorted_entities = sorted(entities, key=lambda x: len(x['entity']), reverse=True)
        
        for entity in sorted_entities:
            entity_text = entity['entity']
            # Replace with normalized form (could be from knowledge base)
            normalized = normalized.replace(entity_text, entity_text.title())
        
        return normalized

class PersonalizationEngine:
    def __init__(self):
        """Initialize personalization engine"""
        self.user_profiles = {}
    
    def update_user_profile(self, user_id: str, query: str, clicked_results: List[str]) -> None:
        """
        Update user profile based on query and interactions
        
        Parameters:
        user_id (str): User identifier
        query (str): Query text
        clicked_results (list): List of clicked result IDs
        """
        if user_id not in self.user_profiles:
            self.user_profiles[user_id] = {
                'query_history': [],
                'clicked_results': [],
                'preferences': {}
            }
        
        # Update query history
        self.user_profiles[user_id]['query_history'].append(query)
        
        # Update clicked results
        self.user_profiles[user_id]['clicked_results'].extend(clicked_results)
        
        # Update preferences based on interactions
        self._update_preferences(user_id)
    
    def _update_preferences(self, user_id: str) -> None:
        """
        Update user preferences based on history
        
        Parameters:
        user_id (str): User identifier
        """
        profile = self.user_profiles[user_id]
        
        # Simple preference extraction based on query history
        recent_queries = profile['query_history'][-10:]  # Last 10 queries
        
        # Count topic mentions
        topics = {}
        for query in recent_queries:
            # Simple topic extraction (in practice, you'd use NLP)
            words = query.lower().split()
            for word in words:
                if len(word) > 3:  # Ignore short words
                    topics[word] = topics.get(word, 0) + 1
        
        # Sort by frequency
        sorted_topics = sorted(topics.items(), key=lambda x: x[1], reverse=True)
        profile['preferences']['topics'] = sorted_topics[:5]  # Top 5 topics
    
    def personalize_results(self, user_id: str, results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Personalize search results for user
        
        Parameters:
        user_id (str): User identifier
        results (list): Search results
        
        Returns:
        list: Personalized results
        """
        if user_id not in self.user_profiles:
            return results  # No personalization if no profile
        
        profile = self.user_profiles[user_id]
        preferences = profile['preferences']
        
        # Simple personalization: boost results related to preferred topics
        if 'topics' in preferences:
            preferred_topics = [topic for topic, _ in preferences['topics']]
            
            personalized_results = []
            for result in results:
                # Calculate relevance boost based on preferred topics
                content = result.get('content', '').lower()
                boost = 1.0
                
                for topic in preferred_topics:
                    if topic in content:
                        boost += 0.1  # 10% boost per matching topic
                
                # Add boosted score
                result_copy = result.copy()
                result_copy['personalized_score'] = result.get('score', 0) * boost
                personalized_results.append(result_copy)
            
            # Sort by personalized score
            personalized_results.sort(key=lambda x: x['personalized_score'], reverse=True)
            return personalized_results
        
        return results

# Example usage
if __name__ == "__main__":
    # Create query processor
    processor = QueryProcessor()
    rewriter = QueryRewriter()
    personalizer = PersonalizationEngine()
    
    # Test query
    query = "What is the capital of USA?"
    
    print(f"Original query: {query}")
    
    # Preprocess
    preprocessed = processor.preprocess_query(query)
    print(f"Preprocessed: {preprocessed}")
    
    # Classify intent
    intent = processor.classify_intent(preprocessed)
    print(f"Intent: {intent}")
    
    # Extract entities
    entities = processor.extract_entities(preprocessed)
    print(f"Entities: {entities}")
    
    # Expand query
    expanded = processor.expand_query(preprocessed, entities)
    print(f"Expanded queries: {expanded}")
    
    # Rewrite for clarity
    rewritten = rewriter.rewrite_for_clarity(preprocessed)
    print(f"Rewritten: {rewritten}")
    
    # Personalization example
    user_id = "user123"
    personalizer.update_user_profile(user_id, "machine learning", ["result1", "result2"])
    personalizer.update_user_profile(user_id, "deep learning", ["result3"])
    personalizer.update_user_profile(user_id, "neural networks", ["result1", "result4"])
    
    sample_results = [
        {'id': 'result1', 'content': 'Introduction to machine learning and neural networks', 'score': 0.9},
        {'id': 'result2', 'content': 'Advanced deep learning techniques', 'score': 0.8},
        {'id': 'result3', 'content': 'Computer vision with convolutional neural networks', 'score': 0.7}
    ]
    
    personalized_results = personalizer.personalize_results(user_id, sample_results)
    print(f"\nPersonalized results for {user_id}:")
    for result in personalized_results:
        print(f"  {result['content']} (Score: {result.get('personalized_score', result['score']):.3f})")