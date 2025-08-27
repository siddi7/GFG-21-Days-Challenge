"""
Document Indexer Module for Intelligent Search Engine
"""
import numpy as np
import faiss
import json
import os
from typing import List, Dict, Any, Tuple
from sentence_transformers import SentenceTransformer
import hashlib

class DocumentIndexer:
    def __init__(self, model_name: str = 'all-MiniLM-L6-v2'):
        """
        Initialize document indexer
        
        Parameters:
        model_name (str): Sentence transformer model name
        """
        self.model_name = model_name
        self.encoder = SentenceTransformer(model_name)
        self.index = None
        self.documents = []
        self.doc_ids = []
    
    def add_documents(self, documents: List[Dict[str, Any]]) -> None:
        """
        Add documents to the index
        
        Parameters:
        documents (list): List of document dictionaries with 'id', 'content', and optional 'metadata'
        """
        print(f"Adding {len(documents)} documents to index...")
        
        # Extract content and IDs
        contents = [doc['content'] for doc in documents]
        ids = [doc['id'] for doc in documents]
        
        # Generate embeddings
        print("Generating embeddings...")
        embeddings = self.encoder.encode(contents, show_progress_bar=True)
        
        # Add to documents list
        self.documents.extend(documents)
        self.doc_ids.extend(ids)
        
        # Initialize FAISS index if not exists
        if self.index is None:
            dimension = embeddings.shape[1]
            self.index = faiss.IndexFlatIP(dimension)  # Inner product for cosine similarity
        
        # Normalize embeddings for cosine similarity
        faiss.normalize_L2(embeddings)
        
        # Add to FAISS index
        self.index.add(embeddings.astype(np.float32))
        
        print(f"Added {len(documents)} documents to index. Total documents: {len(self.documents)}")
    
    def search(self, query: str, k: int = 10) -> List[Dict[str, Any]]:
        """
        Search for documents similar to the query
        
        Parameters:
        query (str): Search query
        k (int): Number of results to return
        
        Returns:
        list: List of search results with scores
        """
        if self.index is None or len(self.documents) == 0:
            return []
        
        # Generate query embedding
        query_embedding = self.encoder.encode([query])
        faiss.normalize_L2(query_embedding)
        
        # Search
        scores, indices = self.index.search(query_embedding.astype(np.float32), min(k, len(self.documents)))
        
        # Format results
        results = []
        for i, (score, idx) in enumerate(zip(scores[0], indices[0])):
            if idx < len(self.documents):
                result = self.documents[idx].copy()
                result['score'] = float(score)
                result['rank'] = i + 1
                results.append(result)
        
        return results
    
    def get_document_count(self) -> int:
        """Get total number of documents in index"""
        return len(self.documents)
    
    def save_index(self, filepath: str) -> None:
        """
        Save index to file
        
        Parameters:
        filepath (str): Path to save index
        """
        # Save FAISS index
        faiss.write_index(self.index, f"{filepath}.faiss")
        
        # Save documents
        index_data = {
            'documents': self.documents,
            'doc_ids': self.doc_ids,
            'model_name': self.model_name
        }
        
        with open(f"{filepath}.json", 'w') as f:
            json.dump(index_data, f, indent=2)
        
        print(f"Index saved to {filepath}")
    
    def load_index(self, filepath: str) -> None:
        """
        Load index from file
        
        Parameters:
        filepath (str): Path to load index
        """
        # Load FAISS index
        self.index = faiss.read_index(f"{filepath}.faiss")
        
        # Load documents
        with open(f"{filepath}.json", 'r') as f:
            index_data = json.load(f)
        
        self.documents = index_data['documents']
        self.doc_ids = index_data['doc_ids']
        self.model_name = index_data['model_name']
        
        # Reinitialize encoder
        self.encoder = SentenceTransformer(self.model_name)
        
        print(f"Index loaded from {filepath}. Total documents: {len(self.documents)}")

class KnowledgeGraphIndexer:
    def __init__(self):
        """Initialize knowledge graph indexer"""
        self.entities = {}
        self.relationships = []
    
    def add_entity(self, entity_id: str, entity_type: str, attributes: Dict[str, Any]) -> None:
        """
        Add entity to knowledge graph
        
        Parameters:
        entity_id (str): Unique identifier for entity
        entity_type (str): Type of entity (person, organization, etc.)
        attributes (dict): Entity attributes
        """
        self.entities[entity_id] = {
            'type': entity_type,
            'attributes': attributes
        }
    
    def add_relationship(self, subject_id: str, predicate: str, object_id: str, 
                        confidence: float = 1.0) -> None:
        """
        Add relationship between entities
        
        Parameters:
        subject_id (str): ID of subject entity
        predicate (str): Relationship type
        object_id (str): ID of object entity
        confidence (float): Confidence score (0.0 to 1.0)
        """
        self.relationships.append({
            'subject': subject_id,
            'predicate': predicate,
            'object': object_id,
            'confidence': confidence
        })
    
    def query_entity(self, entity_id: str) -> Dict[str, Any]:
        """
        Query entity information
        
        Parameters:
        entity_id (str): Entity ID
        
        Returns:
        dict: Entity information
        """
        return self.entities.get(entity_id, {})
    
    def query_relationships(self, entity_id: str) -> List[Dict[str, Any]]:
        """
        Query relationships for an entity
        
        Parameters:
        entity_id (str): Entity ID
        
        Returns:
        list: List of relationships
        """
        relationships = []
        for rel in self.relationships:
            if rel['subject'] == entity_id or rel['object'] == entity_id:
                relationships.append(rel)
        return relationships

# Example usage
if __name__ == "__main__":
    # Create document indexer
    indexer = DocumentIndexer()
    
    # Create sample documents
    sample_documents = [
        {
            'id': 'doc1',
            'content': 'The capital of France is Paris. It is known for the Eiffel Tower.',
            'metadata': {'source': 'geography_book', 'year': 2020}
        },
        {
            'id': 'doc2',
            'content': 'Paris is the largest city in France. It is located in the north-central part of the country.',
            'metadata': {'source': 'encyclopedia', 'year': 2019}
        },
        {
            'id': 'doc3',
            'content': 'The Eiffel Tower is a famous landmark in Paris, France. It was built in 1889.',
            'metadata': {'source': 'tourism_guide', 'year': 2021}
        }
    ]
    
    # Add documents to index
    indexer.add_documents(sample_documents)
    
    # Perform search
    query = "What is the capital of France?"
    results = indexer.search(query, k=3)
    
    print(f"Search results for: {query}")
    for result in results:
        print(f"  Rank {result['rank']}: {result['content'][:100]}... (Score: {result['score']:.3f})")
    
    # Save index
    indexer.save_index("sample_index")
    
    # Create knowledge graph indexer
    kg_indexer = KnowledgeGraphIndexer()
    
    # Add entities
    kg_indexer.add_entity('france', 'country', {'name': 'France', 'capital': 'Paris'})
    kg_indexer.add_entity('paris', 'city', {'name': 'Paris', 'country': 'France'})
    kg_indexer.add_entity('eiffel_tower', 'landmark', {'name': 'Eiffel Tower', 'location': 'Paris'})
    
    # Add relationships
    kg_indexer.add_relationship('paris', 'capital_of', 'france', 0.95)
    kg_indexer.add_relationship('eiffel_tower', 'located_in', 'paris', 0.90)
    
    # Query entity
    france_info = kg_indexer.query_entity('france')
    print(f"\nFrance entity info: {france_info}")
    
    # Query relationships
    paris_rels = kg_indexer.query_relationships('paris')
    print(f"Paris relationships: {paris_rels}")