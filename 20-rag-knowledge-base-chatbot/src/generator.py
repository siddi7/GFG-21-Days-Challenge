"""
Generator Module for RAG-powered Knowledge Base Chatbot
"""
from typing import List, Dict, Any
from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM
import torch

class Generator:
    def __init__(self, model_name: str = "gpt2"):
        """
        Initialize generator
        
        Parameters:
        model_name (str): Name of the language model to use
        """
        self.model_name = model_name
        try:
            # Try to load a more capable model
            self.tokenizer = AutoTokenizer.from_pretrained("sshleifer/distilgpt2")
            self.model = AutoModelForCausalLM.from_pretrained("sshleifer/distilgpt2")
            # Add padding token if it doesn't exist
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
        except Exception as e:
            print(f"Failed to load distilgpt2, falling back to gpt2: {e}")
            self.tokenizer = AutoTokenizer.from_pretrained("gpt2")
            self.model = AutoModelForCausalLM.from_pretrained("gpt2")
            # Add padding token if it doesn't exist
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
    
    def generate_response(self, query: str, context: List[Dict[str, Any]], max_length: int = 200) -> str:
        """
        Generate response based on query and context
        
        Parameters:
        query (str): User query
        context (list): Retrieved context documents
        max_length (int): Maximum length of generated response
        
        Returns:
        str: Generated response
        """
        # Combine context documents
        context_text = "\n".join([doc['content'] for doc in context[:3]])  # Use top 3 documents
        
        # Create prompt
        prompt = f"Context:\n{context_text}\n\nQuestion: {query}\nAnswer:"
        
        # Tokenize
        inputs = self.tokenizer.encode(prompt, return_tensors="pt", truncation=True, max_length=512)
        
        # Generate
        with torch.no_grad():
            outputs = self.model.generate(
                inputs,
                max_length=min(inputs.shape[1] + max_length, 1024),
                num_return_sequences=1,
                temperature=0.7,
                pad_token_id=self.tokenizer.eos_token_id,
                do_sample=True
            )
        
        # Decode and extract answer part
        generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        answer = generated_text[len(prompt):].strip()
        
        # Clean up answer (remove any trailing questions or extra text)
        if "Question:" in answer:
            answer = answer.split("Question:")[0].strip()
        
        return answer if answer else "I couldn't generate a specific answer based on the provided context."
    
    def generate_with_citations(self, query: str, context: List[Dict[str, Any]], max_length: int = 200) -> Dict[str, Any]:
        """
        Generate response with citations
        
        Parameters:
        query (str): User query
        context (list): Retrieved context documents
        max_length (int): Maximum length of generated response
        
        Returns:
        dict: Generated response with citations
        """
        # Generate response
        response = self.generate_response(query, context, max_length)
        
        # Extract citations
        citations = []
        for i, doc in enumerate(context[:3]):  # Use top 3 documents
            citation = {
                "id": doc.get('id', f"doc_{i}"),
                "source": doc.get('metadata', {}).get('source', 'Unknown'),
                "content": doc['content'][:200] + "..." if len(doc['content']) > 200 else doc['content']
            }
            citations.append(citation)
        
        return {
            "response": response,
            "citations": citations
        }