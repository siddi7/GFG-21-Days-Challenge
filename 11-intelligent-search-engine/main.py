"""Main script for 11-intelligent-search-engine"""
import argparse
import os
import sys
import json
from typing import List, Dict, Any
import numpy as np

# Add src directory to Python path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

# Import custom modules
from src.document_indexer import DocumentIndexer, KnowledgeGraphIndexer
from src.query_processor import QueryProcessor, QueryRewriter, PersonalizationEngine
from src.answer_synthesizer import AnswerSynthesizer, EvidenceRanker

def load_sample_documents() -> List[Dict[str, Any]]:
    """Load sample documents for demonstration"""
    sample_documents = [
        {
            'id': 'doc1',
            'content': 'The capital of France is Paris. It is known for the Eiffel Tower and Louvre Museum.',
            'metadata': {'source': 'geography_encyclopedia', 'year': 2020}
        },
        {
            'id': 'doc2',
            'content': 'Paris is the largest city in France. It is located in the north-central part of the country and has a population of over 2 million people.',
            'metadata': {'source': 'urban_database', 'year': 2019}
        },
        {
            'id': 'doc3',
            'content': 'The Eiffel Tower is a famous landmark in Paris, France. It was built in 1889 and stands 330 meters tall.',
            'metadata': {'source': 'tourism_guide', 'year': 2021}
        },
        {
            'id': 'doc4',
            'content': 'Machine learning is a subset of artificial intelligence that enables computers to learn from data without explicit programming.',
            'metadata': {'source': 'tech_encyclopedia', 'year': 2020}
        },
        {
            'id': 'doc5',
            'content': 'Deep learning is a subfield of machine learning that uses neural networks with multiple layers to model complex patterns in data.',
            'metadata': {'source': 'ai_research', 'year': 2021}
        }
    ]
    return sample_documents

def build_index(data_path: str = None, index_path: str = "search_index") -> None:
    """
    Build search index from documents
    
    Parameters:
    data_path (str): Path to document data file
    index_path (str): Path to save index
    """
    print("Building search index...")
    
    # Initialize document indexer
    indexer = DocumentIndexer()
    
    # Load documents
    if data_path and os.path.exists(data_path):
        print(f"Loading documents from {data_path}...")
        with open(data_path, 'r') as f:
            documents = json.load(f)
    else:
        print("Using sample documents for demonstration...")
        documents = load_sample_documents()
    
    # Add documents to index
    indexer.add_documents(documents)
    
    # Save index
    indexer.save_index(index_path)
    print(f"Index built and saved to {index_path}")

def search(query: str, index_path: str = "search_index", user_id: str = None) -> Dict[str, Any]:
    """
    Perform search with query
    
    Parameters:
    query (str): Search query
    index_path (str): Path to search index
    user_id (str): User identifier for personalization
    
    Returns:
    dict: Search results
    """
    print(f"Searching for: {query}")
    
    # Initialize components
    indexer = DocumentIndexer()
    query_processor = QueryProcessor()
    query_rewriter = QueryRewriter()
    personalizer = PersonalizationEngine()
    answer_synthesizer = AnswerSynthesizer()
    evidence_ranker = EvidenceRanker()
    
    # Load index
    if os.path.exists(f"{index_path}.faiss") and os.path.exists(f"{index_path}.json"):
        print("Loading search index...")
        indexer.load_index(index_path)
    else:
        print("No existing index found. Building sample index...")
        build_index()
        indexer.load_index(index_path)
    
    # Process query
    print("Processing query...")
    preprocessed_query = query_processor.preprocess_query(query)
    
    # Classify intent
    intent = query_processor.classify_intent(preprocessed_query)
    print(f"Query intent: {intent['label']} (confidence: {intent['score']:.3f})")
    
    # Extract entities
    entities = query_processor.extract_entities(preprocessed_query)
    print(f"Extracted entities: {len(entities)}")
    for entity in entities:
        print(f"  - {entity['entity']} ({entity['label']}: {entity['score']:.3f})")
    
    # Rewrite query
    rewritten_query = query_rewriter.rewrite_for_clarity(preprocessed_query)
    print(f"Rewritten query: {rewritten_query}")
    
    # Expand query
    expanded_queries = query_processor.expand_query(rewritten_query, entities)
    print(f"Expanded queries: {len(expanded_queries)}")
    
    # Search with original and expanded queries
    all_results = []
    for q in [query] + expanded_queries:
        results = indexer.search(q, k=5)
        all_results.extend(results)
    
    # Remove duplicates and sort by score
    unique_results = {}
    for result in all_results:
        doc_id = result['id']
        if doc_id not in unique_results or result['score'] > unique_results[doc_id]['score']:
            unique_results[doc_id] = result
    
    sorted_results = sorted(unique_results.values(), key=lambda x: x['score'], reverse=True)
    
    # Personalize results if user_id provided
    if user_id:
        print(f"Personalizing results for user: {user_id}")
        sorted_results = personalizer.personalize_results(user_id, sorted_results)
    
    # Synthesize answer
    print("Synthesizing answer...")
    answer = answer_synthesizer.synthesize_answer(query, sorted_results)
    
    # Rank evidence
    if answer['evidence']:
        ranked_evidence = evidence_ranker.rank_evidence(query, answer['evidence'])
        answer['ranked_evidence'] = ranked_evidence
    
    # Prepare results
    results = {
        'query': query,
        'intent': intent,
        'entities': entities,
        'rewritten_query': rewritten_query,
        'expanded_queries': expanded_queries,
        'search_results': sorted_results[:10],  # Top 10 results
        'answer': answer,
        'total_documents': indexer.get_document_count()
    }
    
    return results

def main():
    print("Starting 11-intelligent-search-engine: Intelligent Internet Search Engine...")
    
    # Set up argument parser
    parser = argparse.ArgumentParser(description="Intelligent Internet Search Engine")
    parser.add_argument("--mode", type=str, choices=["build_index", "search"], 
                       default="search", help="Operation mode")
    parser.add_argument("--data_path", type=str, help="Path to document data file")
    parser.add_argument("--index_path", type=str, default="search_index", 
                       help="Path to search index")
    parser.add_argument("--query", type=str, help="Search query")
    parser.add_argument("--user_id", type=str, help="User identifier for personalization")
    
    args = parser.parse_args()
    
    if args.mode == "build_index":
        # Build index
        build_index(args.data_path, args.index_path)
    
    elif args.mode == "search":
        if not args.query:
            # Interactive mode
            print("Interactive search mode. Type 'quit' to exit.")
            while True:
                query = input("\nEnter your search query: ").strip()
                if query.lower() == 'quit':
                    break
                if query:
                    try:
                        results = search(query, args.index_path, args.user_id)
                        display_results(results)
                    except Exception as e:
                        print(f"Error: {e}")
        else:
            # Single query mode
            try:
                results = search(args.query, args.index_path, args.user_id)
                display_results(results)
            except Exception as e:
                print(f"Error: {e}")
    
    else:
        # Demonstration mode
        print("Running demonstration...")
        print("Example usage:")
        print("  python main.py --mode build_index --data_path data/documents.json")
        print("  python main.py --mode search --query \"What is the capital of France?\"")

def display_results(results: Dict[str, Any]) -> None:
    """
    Display search results in a formatted way
    
    Parameters:
    results (dict): Search results
    """
    print("\n" + "="*80)
    print(f"SEARCH RESULTS FOR: {results['query']}")
    print("="*80)
    
    # Query analysis
    print(f"\n🔍 Query Analysis:")
    print(f"  Intent: {results['intent']['label']} (confidence: {results['intent']['score']:.3f})")
    if results['entities']:
        print(f"  Entities: {len(results['entities'])}")
        for entity in results['entities']:
            print(f"    - {entity['entity']} ({entity['label']}: {entity['score']:.3f})")
    else:
        print("  Entities: None detected")
    
    # Answer
    print(f"\n💬 Answer:")
    print(f"  {results['answer']['answer']}")
    print(f"  Confidence: {results['answer']['confidence']:.3f}")
    
    # Evidence
    if results['answer']['evidence']:
        print(f"\n📚 Evidence:")
        for i, evidence in enumerate(results['answer']['evidence'][:2]):  # Top 2 evidence
            print(f"  {i+1}. {evidence[:200]}...")
    
    # Search results
    print(f"\n📄 Top Search Results (out of {results['total_documents']} total documents):")
    for i, result in enumerate(results['search_results'][:5]):  # Top 5 results
        score = result.get('personalized_score', result.get('score', 0))
        print(f"  {i+1}. {result['content'][:100]}... (Score: {score:.3f})")
    
    print("="*80)

if __name__ == "__main__":
    main()