"""
Custom Pipeline Implementations for Hugging Face Pipelines
"""
from transformers import Pipeline, AutoTokenizer, AutoModel
from transformers.pipelines.base import GenericTensor
import torch
import torch.nn.functional as F
from typing import Dict, List, Union
import numpy as np

class TextSimilarityPipeline(Pipeline):
    """
    Custom pipeline for computing text similarity
    """
    def _sanitize_parameters(self, **kwargs):
        preprocess_kwargs = {}
        if "pooling" in kwargs:
            preprocess_kwargs["pooling"] = kwargs["pooling"]
        return preprocess_kwargs, {}, {}
    
    def preprocess(self, inputs, pooling="mean"):
        """
        Preprocess inputs
        
        Parameters:
        inputs: Input texts
        pooling (str): Pooling strategy ('mean', 'max', 'cls')
        
        Returns:
        dict: Preprocessed inputs
        """
        # Tokenize inputs
        if isinstance(inputs, str):
            inputs = [inputs]
        
        # Tokenize all texts
        tokenized = self.tokenizer(
            inputs,
            padding=True,
            truncation=True,
            return_tensors="pt"
        )
        
        return {
            "input_ids": tokenized["input_ids"],
            "attention_mask": tokenized["attention_mask"],
            "pooling": pooling
        }
    
    def _forward(self, model_inputs):
        """
        Forward pass through the model
        
        Parameters:
        model_inputs: Model inputs
        
        Returns:
        dict: Model outputs
        """
        input_ids = model_inputs["input_ids"]
        attention_mask = model_inputs["attention_mask"]
        pooling = model_inputs["pooling"]
        
        # Get model outputs
        with torch.no_grad():
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True
            )
        
        # Get hidden states
        hidden_states = outputs.hidden_states[-1]  # Last layer
        
        # Apply pooling
        if pooling == "mean":
            # Mean pooling
            embeddings = torch.sum(
                hidden_states * attention_mask.unsqueeze(-1), dim=1
            ) / torch.clamp(attention_mask.sum(dim=1, keepdims=True), min=1e-9)
        elif pooling == "max":
            # Max pooling
            embeddings = torch.max(
                hidden_states * attention_mask.unsqueeze(-1), dim=1
            )[0]
        elif pooling == "cls":
            # CLS token
            embeddings = hidden_states[:, 0, :]
        else:
            raise ValueError(f"Unsupported pooling strategy: {pooling}")
        
        # Normalize embeddings
        embeddings = F.normalize(embeddings, p=2, dim=1)
        
        return {
            "embeddings": embeddings,
            "input_ids": input_ids
        }
    
    def postprocess(self, model_outputs):
        """
        Postprocess model outputs
        
        Parameters:
        model_outputs: Model outputs
        
        Returns:
        dict: Similarity scores
        """
        embeddings = model_outputs["embeddings"]
        
        # Compute similarity matrix
        similarity_matrix = torch.matmul(embeddings, embeddings.T)
        
        # Convert to numpy
        similarity_matrix = similarity_matrix.cpu().numpy()
        
        return {
            "similarity_matrix": similarity_matrix,
            "embeddings": embeddings.cpu().numpy()
        }

class ZeroShotClassificationPipeline(Pipeline):
    """
    Custom pipeline for zero-shot classification
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.hypothesis_template = "This example is {}."
    
    def _sanitize_parameters(self, **kwargs):
        preprocess_kwargs = {}
        if "candidate_labels" in kwargs:
            preprocess_kwargs["candidate_labels"] = kwargs["candidate_labels"]
        if "hypothesis_template" in kwargs:
            preprocess_kwargs["hypothesis_template"] = kwargs["hypothesis_template"]
        return preprocess_kwargs, {}, {}
    
    def preprocess(self, inputs, candidate_labels, hypothesis_template=None):
        """
        Preprocess inputs for zero-shot classification
        
        Parameters:
        inputs: Input texts
        candidate_labels: Candidate labels
        hypothesis_template: Hypothesis template
        
        Returns:
        dict: Preprocessed inputs
        """
        if hypothesis_template is None:
            hypothesis_template = self.hypothesis_template
        
        # Handle single input
        if isinstance(inputs, str):
            inputs = [inputs]
        
        # Create hypotheses for each label
        hypotheses = []
        for label in candidate_labels:
            hypothesis = hypothesis_template.format(label)
            hypotheses.append(hypothesis)
        
        # Create premise-hypothesis pairs
        pairs = []
        for text in inputs:
            for hypothesis in hypotheses:
                pairs.append((text, hypothesis))
        
        # Tokenize pairs
        tokenized = self.tokenizer(
            [pair[0] for pair in pairs],
            [pair[1] for pair in pairs],
            padding=True,
            truncation=True,
            return_tensors="pt"
        )
        
        return {
            "input_ids": tokenized["input_ids"],
            "attention_mask": tokenized["attention_mask"],
            "candidate_labels": candidate_labels,
            "num_inputs": len(inputs)
        }
    
    def _forward(self, model_inputs):
        """
        Forward pass through the model
        
        Parameters:
        model_inputs: Model inputs
        
        Returns:
        dict: Model outputs
        """
        input_ids = model_inputs["input_ids"]
        attention_mask = model_inputs["attention_mask"]
        candidate_labels = model_inputs["candidate_labels"]
        num_inputs = model_inputs["num_inputs"]
        
        # Get model outputs
        with torch.no_grad():
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask
            )
        
        # Get logits
        logits = outputs.logits
        
        # Reshape logits
        logits = logits.view(num_inputs, len(candidate_labels), -1)
        
        return {
            "logits": logits,
            "candidate_labels": candidate_labels
        }
    
    def postprocess(self, model_outputs):
        """
        Postprocess model outputs
        
        Parameters:
        model_outputs: Model outputs
        
        Returns:
        dict: Classification results
        """
        logits = model_outputs["logits"]
        candidate_labels = model_outputs["candidate_labels"]
        
        # Apply softmax to get probabilities
        probs = F.softmax(logits, dim=-1)
        
        # Get entailment probabilities (assuming 3-class: contradiction, neutral, entailment)
        if probs.shape[-1] == 3:
            entailment_probs = probs[:, :, -1]  # Last class is entailment
        else:
            # Binary classification case
            entailment_probs = probs[:, :, 1] if probs.shape[-1] == 2 else probs[:, :, 0]
        
        # Convert to list of results
        results = []
        for i in range(entailment_probs.shape[0]):
            # Get scores for each label
            scores = entailment_probs[i].cpu().numpy()
            
            # Sort by scores
            sorted_indices = np.argsort(scores)[::-1]
            
            result = {
                "sequence": f"Input {i+1}",
                "labels": [candidate_labels[idx] for idx in sorted_indices],
                "scores": [float(scores[idx]) for idx in sorted_indices]
            }
            results.append(result)
        
        return results[0] if len(results) == 1 else results

class TextEmbeddingPipeline(Pipeline):
    """
    Custom pipeline for generating text embeddings
    """
    def preprocess(self, inputs):
        """
        Preprocess inputs
        
        Parameters:
        inputs: Input texts
        
        Returns:
        dict: Preprocessed inputs
        """
        # Handle single input
        if isinstance(inputs, str):
            inputs = [inputs]
        
        # Tokenize
        tokenized = self.tokenizer(
            inputs,
            padding=True,
            truncation=True,
            return_tensors="pt"
        )
        
        return {
            "input_ids": tokenized["input_ids"],
            "attention_mask": tokenized["attention_mask"]
        }
    
    def _forward(self, model_inputs):
        """
        Forward pass through the model
        
        Parameters:
        model_inputs: Model inputs
        
        Returns:
        dict: Model outputs
        """
        input_ids = model_inputs["input_ids"]
        attention_mask = model_inputs["attention_mask"]
        
        # Get model outputs
        with torch.no_grad():
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True
            )
        
        # Get last hidden states
        last_hidden_states = outputs.hidden_states[-1]
        
        return {
            "last_hidden_states": last_hidden_states,
            "attention_mask": attention_mask
        }
    
    def postprocess(self, model_outputs):
        """
        Postprocess model outputs to generate embeddings
        
        Parameters:
        model_outputs: Model outputs
        
        Returns:
        list: Text embeddings
        """
        hidden_states = model_outputs["last_hidden_states"]
        attention_mask = model_outputs["attention_mask"]
        
        # Mean pooling
        embeddings = torch.sum(
            hidden_states * attention_mask.unsqueeze(-1), dim=1
        ) / torch.clamp(attention_mask.sum(dim=1, keepdims=True), min=1e-9)
        
        # Normalize embeddings
        embeddings = F.normalize(embeddings, p=2, dim=1)
        
        # Convert to list
        embeddings_list = embeddings.cpu().numpy().tolist()
        
        return embeddings_list

def create_custom_pipeline(pipeline_type: str, model_name: str, **kwargs):
    """
    Create a custom pipeline
    
    Parameters:
    pipeline_type (str): Type of custom pipeline
    model_name (str): Model name
    **kwargs: Additional arguments
    
    Returns:
    Pipeline: Custom pipeline
    """
    # Initialize tokenizer and model
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    
    # Create pipeline based on type
    if pipeline_type == "text_similarity":
        pipeline_class = TextSimilarityPipeline
    elif pipeline_type == "zero_shot_classification":
        pipeline_class = ZeroShotClassificationPipeline
    elif pipeline_type == "text_embedding":
        pipeline_class = TextEmbeddingPipeline
    else:
        raise ValueError(f"Unsupported custom pipeline type: {pipeline_type}")
    
    # Create pipeline
    custom_pipeline = pipeline_class(
        model=model,
        tokenizer=tokenizer,
        **kwargs
    )
    
    return custom_pipeline

class PipelineChain:
    """
    Chain multiple pipelines together
    """
    def __init__(self):
        """Initialize pipeline chain"""
        self.pipelines = []
        self.names = []
    
    def add_pipeline(self, pipeline, name: str):
        """
        Add a pipeline to the chain
        
        Parameters:
        pipeline: Pipeline to add
        name (str): Name of the pipeline
        
        Returns:
        self: Pipeline chain
        """
        self.pipelines.append(pipeline)
        self.names.append(name)
        return self
    
    def run(self, inputs):
        """
        Run all pipelines in the chain
        
        Parameters:
        inputs: Initial inputs
        
        Returns:
        dict: Results from all pipelines
        """
        results = {"initial_input": inputs}
        current_input = inputs
        
        for i, (pipeline, name) in enumerate(zip(self.pipelines, self.names)):
            try:
                result = pipeline(current_input)
                results[name] = result
                # Use result as input for next pipeline if it's a dict with 'text' key
                if isinstance(result, dict) and 'generated_text' in result:
                    current_input = result['generated_text']
                elif isinstance(result, list) and len(result) > 0:
                    if isinstance(result[0], dict) and 'generated_text' in result[0]:
                        current_input = result[0]['generated_text']
            except Exception as e:
                print(f"Error in pipeline '{name}': {e}")
                results[name] = None
        
        return results