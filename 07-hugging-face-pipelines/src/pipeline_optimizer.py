"""
Pipeline Optimizer for Hugging Face Pipelines
"""
import torch
from transformers import pipeline
from transformers import AutoTokenizer, AutoModel
import numpy as np
from typing import Dict, List, Any, Union
import time

class PipelineOptimizer:
    def __init__(self, pipeline_obj):
        """
        Initialize pipeline optimizer
        
        Parameters:
        pipeline_obj: Hugging Face pipeline object
        """
        self.pipeline = pipeline_obj
        self.original_model = pipeline_obj.model
        self.device = pipeline_obj.device
    
    def quantize_model(self):
        """
        Apply quantization to reduce model size and improve inference speed
        
        Returns:
        self: Optimized pipeline
        """
        try:
            # Apply dynamic quantization
            quantized_model = torch.quantization.quantize_dynamic(
                self.original_model,
                {torch.nn.Linear},
                dtype=torch.qint8
            )
            
            # Replace model in pipeline
            self.pipeline.model = quantized_model
            
            print("Model quantization completed successfully")
            return self
            
        except Exception as e:
            print(f"Error during quantization: {e}")
            return self
    
    def prune_model(self, pruning_ratio: float = 0.2):
        """
        Apply pruning to reduce model size
        
        Parameters:
        pruning_ratio (float): Ratio of weights to prune (0.0 to 1.0)
        
        Returns:
        self: Optimized pipeline
        """
        try:
            import torch.nn.utils.prune as prune
            
            # Apply pruning to linear layers
            for name, module in self.original_model.named_modules():
                if isinstance(module, torch.nn.Linear):
                    prune.l1_unstructured(module, name='weight', amount=pruning_ratio)
                    prune.remove(module, 'weight')
            
            print(f"Model pruning completed with ratio {pruning_ratio}")
            return self
            
        except Exception as e:
            print(f"Error during pruning: {e}")
            return self
    
    def compile_model(self):
        """
        Compile model for better performance (PyTorch 2.0+)
        
        Returns:
        self: Optimized pipeline
        """
        try:
            # Compile model if PyTorch 2.0+ is available
            if hasattr(torch, 'compile'):
                compiled_model = torch.compile(self.original_model)
                self.pipeline.model = compiled_model
                print("Model compilation completed successfully")
            else:
                print("PyTorch 2.0+ required for model compilation")
            
            return self
            
        except Exception as e:
            print(f"Error during compilation: {e}")
            return self
    
    def benchmark_performance(self, sample_inputs: List[str], num_iterations: int = 100):
        """
        Benchmark pipeline performance
        
        Parameters:
        sample_inputs (list): Sample inputs for benchmarking
        num_iterations (int): Number of iterations for benchmarking
        
        Returns:
        dict: Performance metrics
        """
        if not sample_inputs:
            print("No sample inputs provided for benchmarking")
            return None
        
        # Warm up
        for _ in range(10):
            _ = self.pipeline(sample_inputs[0])
        
        # Benchmark
        start_time = time.time()
        
        for i in range(num_iterations):
            # Cycle through sample inputs
            input_text = sample_inputs[i % len(sample_inputs)]
            _ = self.pipeline(input_text)
        
        end_time = time.time()
        
        # Calculate metrics
        total_time = end_time - start_time
        avg_time = total_time / num_iterations
        throughput = num_iterations / total_time
        
        return {
            "total_time": total_time,
            "average_time_per_sample": avg_time,
            "throughput_samples_per_second": throughput,
            "num_iterations": num_iterations
        }

class BatchProcessor:
    def __init__(self, pipeline_obj):
        """
        Initialize batch processor
        
        Parameters:
        pipeline_obj: Hugging Face pipeline object
        """
        self.pipeline = pipeline_obj
    
    def process_batch(self, inputs: List[str], batch_size: int = 32, 
                     max_length: int = 512) -> List[Dict]:
        """
        Process inputs in batches with optimized memory usage
        
        Parameters:
        inputs (list): List of input texts
        batch_size (int): Batch size
        max_length (int): Maximum sequence length
        
        Returns:
        list: Processed results
        """
        # Update pipeline tokenizer max length
        if hasattr(self.pipeline, 'tokenizer'):
            self.pipeline.tokenizer.model_max_length = max_length
        
        results = []
        
        try:
            # Process in batches
            for i in range(0, len(inputs), batch_size):
                batch = inputs[i:i + batch_size]
                
                # Process batch
                batch_results = self.pipeline(batch)
                
                # Handle different result formats
                if isinstance(batch_results, list):
                    results.extend(batch_results)
                else:
                    results.append(batch_results)
                
                print(f"Processed batch {i//batch_size + 1}/{(len(inputs)-1)//batch_size + 1}")
            
            return results
            
        except Exception as e:
            print(f"Error during batch processing: {e}")
            return results
    
    def process_large_batch(self, inputs: List[str], batch_size: int = 32,
                          max_memory_gb: float = 4.0) -> List[Dict]:
        """
        Process large batches with memory management
        
        Parameters:
        inputs (list): List of input texts
        batch_size (int): Initial batch size
        max_memory_gb (float): Maximum memory usage in GB
        
        Returns:
        list: Processed results
        """
        import psutil
        import gc
        
        results = []
        
        # Monitor memory usage
        process = psutil.Process()
        
        try:
            for i in range(0, len(inputs), batch_size):
                # Check memory usage
                memory_usage_gb = process.memory_info().rss / (1024 ** 3)
                
                # Reduce batch size if memory usage is high
                if memory_usage_gb > max_memory_gb * 0.8:
                    batch_size = max(1, batch_size // 2)
                    print(f"Reducing batch size to {batch_size} due to high memory usage")
                
                # Get batch
                batch = inputs[i:i + batch_size]
                
                # Process batch
                batch_results = self.pipeline(batch)
                
                # Handle different result formats
                if isinstance(batch_results, list):
                    results.extend(batch_results)
                else:
                    results.append(batch_results)
                
                # Clear cache and collect garbage
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                gc.collect()
                
                print(f"Processed batch {i//batch_size + 1}/{(len(inputs)-1)//batch_size + 1}")
            
            return results
            
        except Exception as e:
            print(f"Error during large batch processing: {e}")
            return results

class PipelineCacher:
    def __init__(self, pipeline_obj):
        """
        Initialize pipeline cacher
        
        Parameters:
        pipeline_obj: Hugging Face pipeline object
        """
        self.pipeline = pipeline_obj
        self.cache = {}
    
    def cached_predict(self, inputs: Union[str, List[str]], 
                      cache_key: str = None) -> Union[Dict, List[Dict]]:
        """
        Make predictions with caching
        
        Parameters:
        inputs (str or list): Input texts
        cache_key (str): Cache key (optional)
        
        Returns:
        dict or list: Prediction results
        """
        # Generate cache key if not provided
        if cache_key is None:
            cache_key = str(hash(str(inputs)))
        
        # Check cache
        if cache_key in self.cache:
            print(f"Cache hit for key: {cache_key}")
            return self.cache[cache_key]
        
        # Make prediction
        try:
            result = self.pipeline(inputs)
            
            # Store in cache
            self.cache[cache_key] = result
            
            return result
            
        except Exception as e:
            print(f"Error during cached prediction: {e}")
            return None
    
    def clear_cache(self):
        """Clear the cache"""
        self.cache.clear()
        print("Cache cleared")
    
    def get_cache_size(self) -> int:
        """
        Get cache size
        
        Returns:
        int: Number of cached items
        """
        return len(self.cache)

class PipelineErrorHandler:
    def __init__(self, pipeline_obj):
        """
        Initialize pipeline error handler
        
        Parameters:
        pipeline_obj: Hugging Face pipeline object
        """
        self.pipeline = pipeline_obj
        self.fallback_pipelines = []
    
    def add_fallback_pipeline(self, fallback_pipeline):
        """
        Add a fallback pipeline
        
        Parameters:
        fallback_pipeline: Fallback pipeline
        
        Returns:
        self: Error handler
        """
        self.fallback_pipelines.append(fallback_pipeline)
        return self
    
    def safe_predict(self, inputs: Union[str, List[str]], 
                    max_retries: int = 3) -> Union[Dict, List[Dict]]:
        """
        Make predictions with error handling and fallbacks
        
        Parameters:
        inputs (str or list): Input texts
        max_retries (int): Maximum number of retries
        
        Returns:
        dict or list: Prediction results
        """
        # Try main pipeline first
        for attempt in range(max_retries):
            try:
                result = self.pipeline(inputs)
                return result
            except Exception as e:
                print(f"Attempt {attempt + 1} failed: {e}")
                if attempt < max_retries - 1:
                    print("Retrying...")
                else:
                    print("Max retries reached")
        
        # Try fallback pipelines
        for i, fallback_pipeline in enumerate(self.fallback_pipelines):
            try:
                print(f"Trying fallback pipeline {i + 1}")
                result = fallback_pipeline(inputs)
                return result
            except Exception as e:
                print(f"Fallback pipeline {i + 1} failed: {e}")
        
        # If all fail, return None
        print("All pipelines failed")
        return None

def compare_pipelines(pipeline1, pipeline2, sample_inputs: List[str]):
    """
    Compare two pipelines
    
    Parameters:
    pipeline1: First pipeline
    pipeline2: Second pipeline
    sample_inputs (list): Sample inputs for comparison
    
    Returns:
    dict: Comparison results
    """
    optimizer1 = PipelineOptimizer(pipeline1)
    optimizer2 = PipelineOptimizer(pipeline2)
    
    # Benchmark both pipelines
    metrics1 = optimizer1.benchmark_performance(sample_inputs)
    metrics2 = optimizer2.benchmark_performance(sample_inputs)
    
    if metrics1 and metrics2:
        # Compare performance
        speedup = metrics1["average_time_per_sample"] / metrics2["average_time_per_sample"]
        
        return {
            "pipeline1_metrics": metrics1,
            "pipeline2_metrics": metrics2,
            "relative_speedup": speedup,
            "pipeline2_is_faster": speedup > 1
        }
    
    return None
