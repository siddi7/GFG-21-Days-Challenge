"""Main script for 07-hugging-face-pipelines"""
import argparse
import torch
import os
import json
from typing import List, Dict
import warnings
warnings.filterwarnings('ignore')

# Import custom modules
from src.pipeline_manager import (
    HuggingFacePipelineManager, TextClassificationPipeline, 
    NamedEntityRecognitionPipeline, QuestionAnsweringPipeline,
    TextGenerationPipeline, TranslationPipeline, SummarizationPipeline
)
from src.custom_pipelines import (
    create_custom_pipeline, PipelineChain
)
from src.pipeline_optimizer import (
    PipelineOptimizer, BatchProcessor, PipelineCacher, PipelineErrorHandler
)

def create_sample_data():
    """Create sample data for demonstration"""
    print("Creating sample data for demonstration...")
    
    # Sample texts for different tasks
    sample_data = {
        "sentiment_texts": [
            "I love this movie! It's absolutely fantastic.",
            "This is the worst film I've ever seen.",
            "The movie was okay, nothing special.",
            "Amazing cinematography and great acting!",
            "Boring plot and poor character development."
        ],
        "ner_texts": [
            "Apple Inc. is an American multinational technology company headquartered in Cupertino, California.",
            "Barack Obama was the 44th President of the United States.",
            "Microsoft was founded by Bill Gates and Paul Allen in Albuquerque, New Mexico."
        ],
        "qa_texts": [
            {
                "question": "What is the capital of France?",
                "context": "France is a country in Europe. The capital of France is Paris."
            },
            {
                "question": "Who wrote Romeo and Juliet?",
                "context": "Romeo and Juliet is a tragedy written by William Shakespeare."
            }
        ],
        "generation_prompts": [
            "The future of artificial intelligence",
            "Once upon a time in a galaxy far far away",
            "Explain quantum computing in simple terms"
        ],
        "translation_texts": [
            "Hello, how are you today?",
            "The weather is beautiful.",
            "I am learning machine learning."
        ],
        "summarization_texts": [
            "Artificial intelligence (AI) is intelligence demonstrated by machines, in contrast to the natural intelligence displayed by humans and animals. Leading AI textbooks define the field as the study of 'intelligent agents': any device that perceives its environment and takes actions that maximize its chance of successfully achieving its goals. Colloquially, the term 'artificial intelligence' is often used to describe machines that mimic 'cognitive' functions that humans associate with the human mind, such as 'learning' and 'problem solving'."
        ]
    }
    
    # Save sample data
    os.makedirs('data', exist_ok=True)
    with open('data/sample_data.json', 'w') as f:
        json.dump(sample_data, f, indent=2)
    
    print("Sample data saved to data/sample_data.json")
    return sample_data

def load_sample_data():
    """Load sample data"""
    try:
        with open('data/sample_data.json', 'r') as f:
            return json.load(f)
    except FileNotFoundError:
        return create_sample_data()

def demonstrate_basic_pipelines(sample_data):
    """Demonstrate basic Hugging Face pipelines"""
    print("\n=== Demonstrating Basic Pipelines ===")
    
    # Text Classification
    print("\n1. Text Classification Pipeline:")
    try:
        classifier = TextClassificationPipeline()
        results = classifier.classify(sample_data["sentiment_texts"][:2])
        print("Sentiment Analysis Results:")
        for i, result in enumerate(results):
            print(f"  Text {i+1}: {result['label']} (Score: {result['score']:.3f})")
    except Exception as e:
        print(f"  Error: {e}")
    
    # Named Entity Recognition
    print("\n2. Named Entity Recognition Pipeline:")
    try:
        ner = NamedEntityRecognitionPipeline()
        results = ner.extract_entities(sample_data["ner_texts"][0])
        print("Named Entities:")
        for entity in results[:3]:  # Show first 3 entities
            print(f"  {entity['entity_group']}: {entity['word']} (Score: {entity['score']:.3f})")
    except Exception as e:
        print(f"  Error: {e}")
    
    # Question Answering
    print("\n3. Question Answering Pipeline:")
    try:
        qa = QuestionAnsweringPipeline()
        qa_example = sample_data["qa_texts"][0]
        result = qa.answer_question(qa_example["question"], qa_example["context"])
        print(f"Question: {qa_example['question']}")
        print(f"Answer: {result['answer']} (Score: {result['score']:.3f})")
    except Exception as e:
        print(f"  Error: {e}")
    
    # Text Generation
    print("\n4. Text Generation Pipeline:")
    try:
        generator = TextGenerationPipeline()
        result = generator.generate_text(sample_data["generation_prompts"][0], max_length=50)
        print(f"Prompt: {sample_data['generation_prompts'][0]}")
        print(f"Generated: {result[0]['generated_text']}")
    except Exception as e:
        print(f"  Error: {e}")
    
    # Translation
    print("\n5. Translation Pipeline:")
    try:
        translator = TranslationPipeline()
        result = translator.translate(sample_data["translation_texts"][0])
        print(f"English: {sample_data['translation_texts'][0]}")
        print(f"Translation: {result['translation_text']}")
    except Exception as e:
        print(f"  Error: {e}")
    
    # Summarization
    print("\n6. Summarization Pipeline:")
    try:
        summarizer = SummarizationPipeline()
        result = summarizer.summarize(sample_data["summarization_texts"][0], max_length=50)
        print("Original text (truncated):")
        print(f"  {sample_data['summarization_texts'][0][:100]}...")
        print(f"Summary: {result['summary_text']}")
    except Exception as e:
        print(f"  Error: {e}")

def demonstrate_custom_pipelines():
    """Demonstrate custom pipelines"""
    print("\n=== Demonstrating Custom Pipelines ===")
    
    # Text Similarity Pipeline
    print("\n1. Text Similarity Pipeline:")
    try:
        similarity_pipeline = create_custom_pipeline(
            "text_similarity", 
            "sentence-transformers/all-MiniLM-L6-v2"
        )
        
        texts = [
            "The cat sits on the mat",
            "A feline is resting on a rug",
            "The dog runs in the park"
        ]
        
        results = similarity_pipeline(texts)
        similarity_matrix = results["similarity_matrix"]
        
        print("Text Similarity Matrix:")
        for i, text1 in enumerate(texts):
            for j, text2 in enumerate(texts):
                print(f"  '{text1[:20]}...' vs '{text2[:20]}...': {similarity_matrix[i][j]:.3f}")
    except Exception as e:
        print(f"  Error: {e}")
    
    # Zero-shot Classification Pipeline
    print("\n2. Zero-shot Classification Pipeline:")
    try:
        zero_shot_pipeline = create_custom_pipeline(
            "zero_shot_classification",
            "facebook/bart-large-mnli"
        )
        
        text = "The stock market reached a new high today"
        candidate_labels = ["finance", "sports", "technology", "politics"]
        
        results = zero_shot_pipeline(text, candidate_labels=candidate_labels)
        print(f"Text: {text}")
        print("Classification Results:")
        for label, score in zip(results["labels"], results["scores"]):
            print(f"  {label}: {score:.3f}")
    except Exception as e:
        print(f"  Error: {e}")

def demonstrate_pipeline_optimization(sample_data):
    """Demonstrate pipeline optimization techniques"""
    print("\n=== Demonstrating Pipeline Optimization ===")
    
    # Initialize a pipeline for optimization
    try:
        classifier = TextClassificationPipeline()
        
        # Benchmark original performance
        print("\n1. Performance Benchmarking:")
        optimizer = PipelineOptimizer(classifier.pipeline)
        sample_inputs = sample_data["sentiment_texts"]
        metrics = optimizer.benchmark_performance(sample_inputs)
        if metrics:
            print(f"  Average time per sample: {metrics['average_time_per_sample']:.4f}s")
            print(f"  Throughput: {metrics['throughput_samples_per_second']:.2f} samples/sec")
        
        # Batch processing
        print("\n2. Batch Processing:")
        batch_processor = BatchProcessor(classifier.pipeline)
        batch_results = batch_processor.process_batch(sample_inputs, batch_size=3)
        print(f"  Processed {len(batch_results)} samples in batches")
        
        # Caching
        print("\n3. Caching:")
        cacher = PipelineCacher(classifier.pipeline)
        cached_result = cacher.cached_predict(sample_inputs[0], cache_key="sample1")
        print(f"  Cached prediction result: {cached_result['label']}")
        print(f"  Cache size: {cacher.get_cache_size()}")
        
        # Error handling
        print("\n4. Error Handling:")
        error_handler = PipelineErrorHandler(classifier.pipeline)
        safe_result = error_handler.safe_predict(sample_inputs[0])
        print(f"  Safe prediction result: {safe_result['label']}")
        
    except Exception as e:
        print(f"  Error during optimization demonstration: {e}")

def demonstrate_pipeline_chaining(sample_data):
    """Demonstrate pipeline chaining"""
    print("\n=== Demonstrating Pipeline Chaining ===")
    
    try:
        # Create a chain of pipelines
        chain = PipelineChain()
        
        # Add text generation pipeline
        generator = TextGenerationPipeline()
        chain.add_pipeline(generator.pipeline, "text_generator")
        
        # For demonstration, we'll show how chaining would work
        print("Pipeline chaining concept:")
        print("  1. Text Generation -> 2. Text Classification -> 3. Summarization")
        print("  This allows complex workflows with minimal code!")
        
    except Exception as e:
        print(f"  Error during chaining demonstration: {e}")

def main():
    print("Starting 07-hugging-face-pipelines...")
    
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Hugging Face Pipelines')
    parser.add_argument('--task', type=str, default='all',
                        help='Task to run (text-classification, ner, qa, generation, translation, summarization, all)')
    parser.add_argument('--input', type=str, default=None,
                        help='Input text for single task')
    parser.add_argument('--mode', type=str, default='demo',
                        choices=['demo', 'batch', 'optimize'],
                        help='Mode of operation')
    parser.add_argument('--input_file', type=str, default='data/sample_data.json',
                        help='Path to input file for batch processing')
    args = parser.parse_args()
    
    # Create necessary directories
    os.makedirs('data', exist_ok=True)
    os.makedirs('models', exist_ok=True)
    os.makedirs('outputs', exist_ok=True)
    
    # Load sample data
    sample_data = load_sample_data()
    
    if args.mode == 'demo':
        # Demonstrate all pipelines
        demonstrate_basic_pipelines(sample_data)
        demonstrate_custom_pipelines()
        demonstrate_pipeline_optimization(sample_data)
        demonstrate_pipeline_chaining(sample_data)
    
    elif args.mode == 'batch':
        # Batch processing mode
        print("Running batch processing...")
        try:
            # Load input data
            if os.path.exists(args.input_file):
                with open(args.input_file, 'r') as f:
                    input_data = json.load(f)
            else:
                input_data = sample_data
            
            # Process different types of data
            classifier = TextClassificationPipeline()
            batch_processor = BatchProcessor(classifier.pipeline)
            
            # Process sentiment texts in batch
            if "sentiment_texts" in input_data:
                results = batch_processor.process_batch(
                    input_data["sentiment_texts"], 
                    batch_size=4
                )
                print(f"Batch processed {len(results)} sentiment texts")
                
                # Save results
                output_path = 'outputs/batch_results.json'
                with open(output_path, 'w') as f:
                    json.dump(results, f, indent=2)
                print(f"Results saved to {output_path}")
            
        except Exception as e:
            print(f"Error during batch processing: {e}")
    
    elif args.mode == 'optimize':
        # Optimization mode
        print("Running pipeline optimization...")
        demonstrate_pipeline_optimization(sample_data)
    
    else:
        # Run specific task
        print(f"Running task: {args.task}")
        
        try:
            if args.task == 'text-classification':
                classifier = TextClassificationPipeline()
                result = classifier.classify(args.input or sample_data["sentiment_texts"][0])
                print(f"Classification result: {result}")
                
            elif args.task == 'ner':
                ner = NamedEntityRecognitionPipeline()
                result = ner.extract_entities(args.input or sample_data["ner_texts"][0])
                print(f"NER result: {result}")
                
            elif args.task == 'qa':
                qa = QuestionAnsweringPipeline()
                # For QA, we need both question and context
                if args.input:
                    # Assume input is in format "question|context"
                    parts = args.input.split('|')
                    if len(parts) == 2:
                        result = qa.answer_question(parts[0], parts[1])
                        print(f"QA result: {result}")
                    else:
                        print("For QA task, input should be in format 'question|context'")
                else:
                    qa_example = sample_data["qa_texts"][0]
                    result = qa.answer_question(qa_example["question"], qa_example["context"])
                    print(f"QA result: {result}")
            
            elif args.task == 'generation':
                generator = TextGenerationPipeline()
                result = generator.generate_text(args.input or sample_data["generation_prompts"][0])
                print(f"Generated text: {result[0]['generated_text']}")
            
            elif args.task == 'translation':
                translator = TranslationPipeline()
                result = translator.translate(args.input or sample_data["translation_texts"][0])
                print(f"Translation: {result['translation_text']}")
            
            elif args.task == 'summarization':
                summarizer = SummarizationPipeline()
                result = summarizer.summarize(args.input or sample_data["summarization_texts"][0])
                print(f"Summary: {result['summary_text']}")
            
        except Exception as e:
            print(f"Error running task '{args.task}': {e}")
    
    print("\nFor real applications, you can use these one-line solutions with your own data!")
    print("Execution completed successfully!")

if __name__ == "__main__":
    main()