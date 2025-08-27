"""
Knowledge Base Module for RAG-powered Knowledge Base Chatbot
"""
import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
import numpy as np
import json
import os
from typing import List, Dict, Any, Tuple
import hashlib

class KnowledgeBase:
    def __init__(self, persist_directory: str = "chroma_db", model_name: str = 'all-MiniLM-L6-v2'):
        """
        Initialize knowledge base
        
        Parameters:
        persist_directory (str): Directory to persist ChromaDB
        model_name (str): Sentence transformer model name
        """
        self.persist_directory = persist_directory
        self.model_name = model_name
        self.encoder = SentenceTransformer(model_name)
        
        # Initialize ChromaDB client
        self.client = chromadb.PersistentClient(
            path=persist_directory,
            settings=Settings(
                anonymized_telemetry=False
            )
        )
        
        # Create or get collection
        self.collection = self.client.get_or_create_collection(
            name="knowledge_base",
            metadata={"description": "RAG Knowledge Base"}
        )
    
    def add_documents(self, documents: List[Dict[str, Any]]) -> None:
        """
        Add documents to knowledge base
        
        Parameters:
        documents (list): List of document dictionaries with 'content' and optional 'metadata'
        """
        print(f"Adding {len(documents)} documents to knowledge base...")
        
        # Prepare data for ChromaDB
        ids = []
        contents = []
        metadatas = []
        
        for i, doc in enumerate(documents):
            # Generate unique ID
            content_hash = hashlib.md5(doc['content'].encode()).hexdigest()
            doc_id = f"doc_{i}_{content_hash[:8]}"
            
            ids.append(doc_id)
            contents.append(doc['content'])
            metadatas.append(doc.get('metadata', {}))
        
        # Generate embeddings
        print("Generating embeddings...")
        embeddings = self.encoder.encode(contents)
        
        # Add to ChromaDB
        self.collection.add(
            ids=ids,
            embeddings=embeddings.tolist(),
            documents=contents,
            metadatas=metadatas
        )
        
        print(f"Added {len(documents)} documents to knowledge base")
    
    def search(self, query: str, k: int = 5, threshold: float = 0.0) -> List[Dict[str, Any]]:
        """
        Search knowledge base for relevant documents
        
        Parameters:
        query (str): Search query
        k (int): Number of results to return
        threshold (float): Minimum similarity threshold
        
        Returns:
        list: List of relevant documents with scores
        """
        # Generate query embedding
        query_embedding = self.encoder.encode([query])
        
        # Search
        results = self.collection.query(
            query_embeddings=query_embedding.tolist(),
            n_results=k,
            include=["documents", "metadatas", "distances"]
        )
        
        # Format results
        formatted_results = []
        for i in range(len(results['ids'][0])):
            distance = results['distances'][0][i]
            similarity = 1 - distance  # Convert distance to similarity
            
            if similarity >= threshold:
                formatted_results.append({
                    'id': results['ids'][0][i],
                    'content': results['documents'][0][i],
                    'metadata': results['metadatas'][0][i],
                    'similarity': similarity
                })
        
        return formatted_results
    
    def get_document_count(self) -> int:
        """Get total number of documents in knowledge base"""
        return self.collection.count()
    
    def delete_documents(self, ids: List[str]) -> None:
        """
        Delete documents from knowledge base
        
        Parameters:
        ids (list): List of document IDs to delete
        """
        self.collection.delete(ids=ids)
        print(f"Deleted {len(ids)} documents from knowledge base")
    
    def update_document(self, doc_id: str, content: str, metadata: Dict[str, Any] = None) -> None:
        """
        Update document in knowledge base
        
        Parameters:
        doc_id (str): Document ID
        content (str): Updated content
        metadata (dict): Updated metadata
        """
        # Generate new embedding
        embedding = self.encoder.encode([content])
        
        # Update in ChromaDB
        self.collection.update(
            ids=[doc_id],
            embeddings=embedding.tolist(),
            documents=[content],
            metadatas=[metadata] if metadata else None
        )
        
        print(f"Updated document {doc_id}")

class DocumentProcessor:
    def __init__(self):
        """Initialize document processor"""
        pass
    
    def chunk_document(self, content: str, chunk_size: int = 500, overlap: int = 50) -> List[Dict[str, Any]]:
        """
        Split document into chunks
        
        Parameters:
        content (str): Document content
        chunk_size (int): Maximum chunk size in characters
        overlap (int): Overlap between chunks
        
        Returns:
        list: List of document chunks
        """
        chunks = []
        words = content.split()
        
        # Create overlapping chunks
        for i in range(0, len(words), chunk_size - overlap):
            chunk_words = words[i:i + chunk_size]
            chunk_content = ' '.join(chunk_words)
            
            if chunk_content.strip():
                chunks.append({
                    'content': chunk_content,
                    'metadata': {
                        'chunk_index': len(chunks),
                        'total_words': len(chunk_words)
                    }
                })
        
        return chunks
    
    def extract_metadata(self, content: str) -> Dict[str, Any]:
        """
        Extract metadata from document content
        
        Parameters:
        content (str): Document content
        
        Returns:
        dict: Extracted metadata
        """
        metadata = {}
        
        # Extract basic statistics
        metadata['word_count'] = len(content.split())
        metadata['char_count'] = len(content)
        metadata['line_count'] = len(content.splitlines())
        
        # Extract potential title (first line or sentence)
        lines = content.splitlines()
        if lines:
            metadata['title'] = lines[0][:100]  # First 100 characters of first line
        
        # Extract potential categories (based on keywords)
        categories = []
        content_lower = content.lower()
        
        if any(word in content_lower for word in ['technology', 'computer', 'software']):
            categories.append('technology')
        if any(word in content_lower for word in ['science', 'research', 'study']):
            categories.append('science')
        if any(word in content_lower for word in ['business', 'finance', 'market']):
            categories.append('business')
        if any(word in content_lower for word in ['health', 'medical', 'disease']):
            categories.append('health')
        
        if categories:
            metadata['categories'] = categories
        
        return metadata

class KnowledgeBaseManager:
    def __init__(self, kb_path: str = "chroma_db"):
        """Initialize knowledge base manager"""
        self.kb_path = kb_path
        self.knowledge_base = KnowledgeBase(persist_directory=kb_path)
        self.document_processor = DocumentProcessor()
    
    def build_knowledge_base(self, data_path: str) -> None:
        """
        Build knowledge base from data file
        
        Parameters:
        data_path (str): Path to data file (JSON format)
        """
        print(f"Building knowledge base from {data_path}...")
        
        # Load data
        if data_path.endswith('.json'):
            with open(data_path, 'r') as f:
                data = json.load(f)
        else:
            raise ValueError("Only JSON format is supported")
        
        # Process documents
        processed_documents = []
        for item in data:
            content = item.get('content', '')
            if content:
                # Chunk document if it's too long
                if len(content.split()) > 1000:  # If more than 1000 words
                    chunks = self.document_processor.chunk_document(content)
                    processed_documents.extend(chunks)
                else:
                    # Add metadata
                    metadata = item.get('metadata', {})
                    metadata.update(self.document_processor.extract_metadata(content))
                    processed_documents.append({
                        'content': content,
                        'metadata': metadata
                    })
        
        # Add to knowledge base
        self.knowledge_base.add_documents(processed_documents)
        print(f"Knowledge base built with {len(processed_documents)} documents")
    
    def query_knowledge_base(self, query: str, k: int = 5) -> List[Dict[str, Any]]:
        """
        Query knowledge base
        
        Parameters:
        query (str): Query text
        k (int): Number of results
        
        Returns:
        list: Query results
        """
        return self.knowledge_base.search(query, k=k)
    
    def get_statistics(self) -> Dict[str, Any]:
        """
        Get knowledge base statistics
        
        Returns:
        dict: Statistics
        """
        return {
            'document_count': self.knowledge_base.get_document_count(),
            'collections': [col.name for col in self.knowledge_base.client.list_collections()]
        }

# Example usage
if __name__ == "__main__":
    # Create knowledge base manager
    kb_manager = KnowledgeBaseManager()
    
    # Create sample documents
    sample_documents = [
        {
            'content': 'The Earth is the third planet from the Sun and the only astronomical object known to harbor life. About 29.2% of Earth\'s surface is land consisting of continents and islands.',
            'metadata': {'source': 'astronomy_encyclopedia', 'topic': 'earth_science'}
        },
        {
            'content': 'Machine learning is a subset of artificial intelligence that provides systems the ability to automatically learn and improve from experience without being explicitly programmed.',
            'metadata': {'source': 'tech_handbook', 'topic': 'computer_science'}
        },
        {
            'content': 'The human brain is the central organ of the human nervous system and serves as the primary control center for the body. It has a cortex of grey matter and is divided into left and right hemispheres.',
            'metadata': {'source': 'biology_textbook', 'topic': 'neuroscience'}
        }
    ]
    
    # Add documents to knowledge base
    kb = KnowledgeBase()
    kb.add_documents(sample_documents)
    
    # Search knowledge base
    query = "What is machine learning?"
    results = kb.search(query, k=3)
    
    print(f"Search results for: {query}")
    for result in results:
        print(f"  Similarity: {result['similarity']:.3f}")
        print(f"  Content: {result['content'][:100]}...")
        print(f"  Metadata: {result['metadata']}")
        print()
    
    # Test document processor
    processor = DocumentProcessor()
    
    # Test chunking
    long_text = " ".join(["This is a long document with many words. "] * 50)  # 50 repetitions
    chunks = processor.chunk_document(long_text, chunk_size=50, overlap=10)
    print(f"Chunked long document into {len(chunks)} chunks")
    
    # Test metadata extraction
    metadata = processor.extract_metadata(sample_documents[1]['content'])
    print(f"Extracted metadata: {metadata}")