"""
Pipeline Manager for Hugging Face Pipelines
"""
from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification
from transformers import AutoModelForQuestionAnswering, AutoModelForTokenClassification
from transformers import AutoModelForCausalLM, AutoModelForSeq2SeqLM
import torch
import numpy as np
import pandas as pd
from typing import List, Dict, Any, Union
import warnings
warnings.filterwarnings('ignore')

class HuggingFacePipelineManager:
    def __init__(self):
        """Initialize pipeline manager"""
        self.pipelines = {}
        self.device = 0 if torch.cuda.is_available() else -1
    
    def load_pipeline(self, task: str, model: str = None, tokenizer: str = None, 
                     pipeline_kwargs: Dict = None):
        """
        Load a Hugging Face pipeline
        
        Parameters:
        task (str): Task name (e.g., 'text-classification', 'ner', 'question-answering')
        model (str): Model name or path
        tokenizer (str): Tokenizer name or path
        pipeline_kwargs (dict): Additional pipeline arguments
        
        Returns:
        pipeline: Hugging Face pipeline
        """
        if pipeline_kwargs is None:
            pipeline_kwargs = {}
        
        # Set device
        pipeline_kwargs['device'] = self.device
        
        try:
            # Create pipeline
            if model and tokenizer:
                pipe = pipeline(task, model=model, tokenizer=tokenizer, **pipeline_kwargs)
            elif model:
                pipe = pipeline(task, model=model, **pipeline_kwargs)
            else:
                pipe = pipeline(task, **pipeline_kwargs)
            
            # Store pipeline
            self.pipelines[task] = pipe
            
            print(f"Pipeline for '{task}' loaded successfully")
            return pipe
        
        except Exception as e:
            print(f"Error loading pipeline for '{task}': {e}")
            return None
    
    def run_pipeline(self, task: str, inputs: Union[str, List[str]], 
                    **kwargs) -> Union[Dict, List[Dict]]:
        """
        Run a pipeline on inputs
        
        Parameters:
        task (str): Task name
        inputs (str or list): Input text(s)
        **kwargs: Additional arguments for the pipeline
        
        Returns:
        dict or list: Pipeline output(s)
        """
        if task not in self.pipelines:
            print(f"Pipeline for '{task}' not found. Please load it first.")
            return None
        
        try:
            # Run pipeline
            result = self.pipelines[task](inputs, **kwargs)
            return result
        
        except Exception as e:
            print(f"Error running pipeline for '{task}': {e}")
            return None
    
    def batch_process(self, task: str, inputs: List[str], 
                     batch_size: int = 32) -> List[Dict]:
        """
        Process inputs in batches
        
        Parameters:
        task (str): Task name
        inputs (list): List of input texts
        batch_size (int): Batch size
        
        Returns:
        list: List of results
        """
        if task not in self.pipelines:
            print(f"Pipeline for '{task}' not found. Please load it first.")
            return []
        
        results = []
        
        try:
            # Process in batches
            for i in range(0, len(inputs), batch_size):
                batch = inputs[i:i + batch_size]
                batch_results = self.pipelines[task](batch)
                results.extend(batch_results)
                
                print(f"Processed batch {i//batch_size + 1}/{(len(inputs)-1)//batch_size + 1}")
            
            return results
        
        except Exception as e:
            print(f"Error during batch processing for '{task}': {e}")
            return []
    
    def get_available_tasks(self) -> List[str]:
        """
        Get list of available tasks
        
        Returns:
        list: Available task names
        """
        return [
            'text-classification',
            'token-classification',
            'question-answering',
            'fill-mask',
            'text-generation',
            'translation',
            'summarization',
            'feature-extraction',
            'image-classification',
            'automatic-speech-recognition'
        ]

class TextClassificationPipeline:
    def __init__(self, model_name: str = "cardiffnlp/twitter-roberta-base-sentiment-latest"):
        """
        Initialize text classification pipeline
        
        Parameters:
        model_name (str): Pre-trained model name
        """
        self.model_name = model_name
        self.pipeline = None
        self.load_pipeline()
    
    def load_pipeline(self):
        """Load the classification pipeline"""
        try:
            self.pipeline = pipeline(
                "text-classification",
                model=self.model_name,
                device=0 if torch.cuda.is_available() else -1
            )
            print(f"Text classification pipeline loaded with model: {self.model_name}")
        except Exception as e:
            print(f"Error loading text classification pipeline: {e}")
            # Fallback to default model
            self.pipeline = pipeline("text-classification")
    
    def classify(self, text: Union[str, List[str]]) -> Union[Dict, List[Dict]]:
        """
        Classify text sentiment
        
        Parameters:
        text (str or list): Text to classify
        
        Returns:
        dict or list: Classification results
        """
        if self.pipeline is None:
            print("Pipeline not loaded")
            return None
        
        try:
            result = self.pipeline(text)
            return result
        except Exception as e:
            print(f"Error during classification: {e}")
            return None
    
    def classify_batch(self, texts: List[str], batch_size: int = 32) -> List[Dict]:
        """
        Classify texts in batches
        
        Parameters:
        texts (list): List of texts to classify
        batch_size (int): Batch size
        
        Returns:
        list: Classification results
        """
        if self.pipeline is None:
            print("Pipeline not loaded")
            return []
        
        results = []
        try:
            for i in range(0, len(texts), batch_size):
                batch = texts[i:i + batch_size]
                batch_results = self.pipeline(batch)
                results.extend(batch_results)
            return results
        except Exception as e:
            print(f"Error during batch classification: {e}")
            return []

class NamedEntityRecognitionPipeline:
    def __init__(self, model_name: str = "dbmdz/bert-large-cased-finetuned-conll03-english"):
        """
        Initialize NER pipeline
        
        Parameters:
        model_name (str): Pre-trained model name
        """
        self.model_name = model_name
        self.pipeline = None
        self.load_pipeline()
    
    def load_pipeline(self):
        """Load the NER pipeline"""
        try:
            self.pipeline = pipeline(
                "token-classification",
                model=self.model_name,
                device=0 if torch.cuda.is_available() else -1,
                aggregation_strategy="simple"
            )
            print(f"NER pipeline loaded with model: {self.model_name}")
        except Exception as e:
            print(f"Error loading NER pipeline: {e}")
            # Fallback to default model
            self.pipeline = pipeline("token-classification", aggregation_strategy="simple")
    
    def extract_entities(self, text: Union[str, List[str]]) -> Union[List[Dict], List[List[Dict]]]:
        """
        Extract named entities from text
        
        Parameters:
        text (str or list): Text to process
        
        Returns:
        list: Extracted entities
        """
        if self.pipeline is None:
            print("Pipeline not loaded")
            return None
        
        try:
            result = self.pipeline(text)
            return result
        except Exception as e:
            print(f"Error during entity extraction: {e}")
            return None

class QuestionAnsweringPipeline:
    def __init__(self, model_name: str = "deepset/roberta-base-squad2"):
        """
        Initialize QA pipeline
        
        Parameters:
        model_name (str): Pre-trained model name
        """
        self.model_name = model_name
        self.pipeline = None
        self.load_pipeline()
    
    def load_pipeline(self):
        """Load the QA pipeline"""
        try:
            self.pipeline = pipeline(
                "question-answering",
                model=self.model_name,
                device=0 if torch.cuda.is_available() else -1
            )
            print(f"QA pipeline loaded with model: {self.model_name}")
        except Exception as e:
            print(f"Error loading QA pipeline: {e}")
            # Fallback to default model
            self.pipeline = pipeline("question-answering")
    
    def answer_question(self, question: str, context: str) -> Dict:
        """
        Answer a question given context
        
        Parameters:
        question (str): Question to answer
        context (str): Context to search for answer
        
        Returns:
        dict: Answer and confidence score
        """
        if self.pipeline is None:
            print("Pipeline not loaded")
            return None
        
        try:
            result = self.pipeline(question=question, context=context)
            return result
        except Exception as e:
            print(f"Error during question answering: {e}")
            return None

class TextGenerationPipeline:
    def __init__(self, model_name: str = "gpt2"):
        """
        Initialize text generation pipeline
        
        Parameters:
        model_name (str): Pre-trained model name
        """
        self.model_name = model_name
        self.pipeline = None
        self.load_pipeline()
    
    def load_pipeline(self):
        """Load the text generation pipeline"""
        try:
            self.pipeline = pipeline(
                "text-generation",
                model=self.model_name,
                device=0 if torch.cuda.is_available() else -1
            )
            print(f"Text generation pipeline loaded with model: {self.model_name}")
        except Exception as e:
            print(f"Error loading text generation pipeline: {e}")
            # Fallback to default model
            self.pipeline = pipeline("text-generation")
    
    def generate_text(self, prompt: str, max_length: int = 100, 
                     num_return_sequences: int = 1, **kwargs) -> List[Dict]:
        """
        Generate text from prompt
        
        Parameters:
        prompt (str): Prompt text
        max_length (int): Maximum length of generated text
        num_return_sequences (int): Number of sequences to generate
        **kwargs: Additional generation parameters
        
        Returns:
        list: Generated texts
        """
        if self.pipeline is None:
            print("Pipeline not loaded")
            return None
        
        try:
            # Set default parameters
            gen_kwargs = {
                "max_length": max_length,
                "num_return_sequences": num_return_sequences,
                "pad_token_id": 50256  # EOS token for GPT-2
            }
            gen_kwargs.update(kwargs)
            
            result = self.pipeline(prompt, **gen_kwargs)
            return result
        except Exception as e:
            print(f"Error during text generation: {e}")
            return None

class TranslationPipeline:
    def __init__(self, model_name: str = "Helsinki-NLP/opus-mt-en-fr"):
        """
        Initialize translation pipeline
        
        Parameters:
        model_name (str): Pre-trained model name
        """
        self.model_name = model_name
        self.pipeline = None
        self.load_pipeline()
    
    def load_pipeline(self):
        """Load the translation pipeline"""
        try:
            self.pipeline = pipeline(
                "translation",
                model=self.model_name,
                device=0 if torch.cuda.is_available() else -1
            )
            print(f"Translation pipeline loaded with model: {self.model_name}")
        except Exception as e:
            print(f"Error loading translation pipeline: {e}")
            # Fallback to default model
            self.pipeline = pipeline("translation")
    
    def translate(self, text: str, src_lang: str = None, tgt_lang: str = None) -> Dict:
        """
        Translate text
        
        Parameters:
        text (str): Text to translate
        src_lang (str): Source language (optional)
        tgt_lang (str): Target language (optional)
        
        Returns:
        dict: Translation result
        """
        if self.pipeline is None:
            print("Pipeline not loaded")
            return None
        
        try:
            # Prepare translation arguments
            trans_args = {"text": text}
            if src_lang:
                trans_args["src_lang"] = src_lang
            if tgt_lang:
                trans_args["tgt_lang"] = tgt_lang
            
            result = self.pipeline(**trans_args)
            return result[0] if isinstance(result, list) else result
        except Exception as e:
            print(f"Error during translation: {e}")
            return None

class SummarizationPipeline:
    def __init__(self, model_name: str = "facebook/bart-large-cnn"):
        """
        Initialize summarization pipeline
        
        Parameters:
        model_name (str): Pre-trained model name
        """
        self.model_name = model_name
        self.pipeline = None
        self.load_pipeline()
    
    def load_pipeline(self):
        """Load the summarization pipeline"""
        try:
            self.pipeline = pipeline(
                "summarization",
                model=self.model_name,
                device=0 if torch.cuda.is_available() else -1
            )
            print(f"Summarization pipeline loaded with model: {self.model_name}")
        except Exception as e:
            print(f"Error loading summarization pipeline: {e}")
            # Fallback to default model
            self.pipeline = pipeline("summarization")
    
    def summarize(self, text: str, max_length: int = 130, min_length: int = 30) -> Dict:
        """
        Summarize text
        
        Parameters:
        text (str): Text to summarize
        max_length (int): Maximum length of summary
        min_length (int): Minimum length of summary
        
        Returns:
        dict: Summary result
        """
        if self.pipeline is None:
            print("Pipeline not loaded")
            return None
        
        try:
            result = self.pipeline(
                text, 
                max_length=max_length, 
                min_length=min_length, 
                do_sample=False
            )
            return result[0] if isinstance(result, list) else result
        except Exception as e:
            print(f"Error during summarization: {e}")
            return None