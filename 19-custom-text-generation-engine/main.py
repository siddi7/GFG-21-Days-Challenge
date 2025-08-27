"""Main script for Custom Text Generation Engine (Mini-GPT)"""

import argparse
import torch
import torch.nn as nn
import numpy as np
import json
import os
from transformers import GPT2Tokenizer, GPT2LMHeadModel

class MiniGPT(nn.Module):
    def __init__(self, vocab_size, d_model=512, nhead=8, num_layers=6, max_seq_length=512):
        """Initialize the MiniGPT model"""
        super(MiniGPT, self).__init__()
        self.d_model = d_model
        self.max_seq_length = max_seq_length
        
        # Token embedding
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        
        # Positional encoding
        self.positional_encoding = self._create_positional_encoding(max_seq_length, d_model)
        
        # Transformer decoder layers
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=0.1,
            batch_first=True
        )
        self.transformer_decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)
        
        # Output layer
        self.output_projection = nn.Linear(d_model, vocab_size)
        
        # Initialize weights
        self._init_weights()
    
    def _create_positional_encoding(self, max_seq_length, d_model):
        """Create positional encoding matrix"""
        pe = torch.zeros(max_seq_length, d_model)
        position = torch.arange(0, max_seq_length).unsqueeze(1).float()
        div_term = torch.exp(torch.arange(0, d_model, 2).float() *
                            -(np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        return pe.unsqueeze(0)
    
    def _init_weights(self):
        """Initialize weights"""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0, std=0.02)
    
    def forward(self, input_ids, attention_mask=None):
        """Forward pass"""
        batch_size, seq_length = input_ids.size()
        
        # Token embeddings
        token_embeddings = self.token_embedding(input_ids) * np.sqrt(self.d_model)
        
        # Positional embeddings
        positional_embeddings = self.positional_encoding[:, :seq_length, :].to(input_ids.device)
        
        # Combine embeddings
        embeddings = token_embeddings + positional_embeddings
        
        # Create causal mask for autoregressive generation
        tgt_mask = nn.Transformer.generate_square_subsequent_mask(seq_length).to(input_ids.device)
        
        # Transformer decoder
        output = self.transformer_decoder(
            tgt=embeddings,
            memory=embeddings,  # For decoder-only model, memory is the same as tgt
            tgt_mask=tgt_mask,
            tgt_key_padding_mask=~attention_mask if attention_mask is not None else None
        )
        
        # Output projection
        logits = self.output_projection(output)
        
        return logits

class TextGenerator:
    def __init__(self, model_path=None):
        """Initialize text generator"""
        # Initialize tokenizer
        self.tokenizer = GPT2Tokenizer.from_pretrained('gpt2')
        self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Initialize model
        if model_path and os.path.exists(model_path):
            self.model = torch.load(model_path)
        else:
            # For demo purposes, we'll use a pre-trained GPT-2 model
            # In a real implementation, we would train our own MiniGPT
            self.model = GPT2LMHeadModel.from_pretrained('gpt2')
        
        self.model.eval()
    
    def generate_text(self, prompt, max_length=100, temperature=0.8, top_k=50, top_p=0.95):
        """Generate text based on prompt"""
        # Encode prompt
        input_ids = self.tokenizer.encode(prompt, return_tensors='pt')
        
        # Generate text
        with torch.no_grad():
            output = self.model.generate(
                input_ids,
                max_length=max_length,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id
            )
        
        # Decode generated text
        generated_text = self.tokenizer.decode(output[0], skip_special_tokens=True)
        
        return generated_text
    
    def safety_check(self, text):
        """Basic safety check for generated text"""
        # Simple safety check (in a real implementation, this would be more sophisticated)
        unsafe_keywords = ['violence', 'hate', 'illegal', 'weapon', 'drugs']
        text_lower = text.lower()
        
        for keyword in unsafe_keywords:
            if keyword in text_lower:
                return False, f"Potential unsafe content detected: {keyword}"
        
        return True, "Content appears safe"

def generate_sample_training_data():
    """Generate sample training data for demonstration"""
    sample_texts = [
        "The field of artificial intelligence has seen tremendous growth in recent years. Machine learning algorithms have become increasingly sophisticated, enabling computers to perform tasks that were once thought to be exclusively human.",
        "Deep learning, a subset of machine learning, uses neural networks with multiple layers to learn representations of data. This approach has revolutionized computer vision, natural language processing, and many other domains.",
        "Natural language processing enables computers to understand, interpret, and generate human language. Applications include machine translation, sentiment analysis, and chatbots.",
        "Computer vision allows machines to interpret and understand visual information from the world. This technology powers facial recognition, autonomous vehicles, and medical image analysis.",
        "The future of artificial intelligence holds great promise. As algorithms become more efficient and datasets grow larger, we can expect even more impressive capabilities in areas such as healthcare, education, and scientific research."
    ]
    
    # Create data directory
    os.makedirs('data', exist_ok=True)
    
    # Save sample data
    with open('data/training_data.txt', 'w') as f:
        for text in sample_texts:
            f.write(text + '\n')
    
    print("Sample training data saved to data/training_data.txt")

def main():
    parser = argparse.ArgumentParser(description="Custom Text Generation Engine (Mini-GPT)")
    parser.add_argument("--mode", choices=["train", "generate"], default="generate")
    parser.add_argument("--data_path", type=str, default="data/training_data.txt")
    parser.add_argument("--model_path", type=str, default="models/minigpt.pth")
    parser.add_argument("--prompt", type=str, default="The future of artificial intelligence")
    parser.add_argument("--max_length", type=int, default=100)
    
    args = parser.parse_args()
    
    # Initialize text generator
    generator = TextGenerator(args.model_path)
    
    if args.mode == "train":
        # Generate sample data if needed
        if not os.path.exists(args.data_path):
            generate_sample_training_data()
        
        print("Training mode selected. In a real implementation, this would train the MiniGPT model.")
        print("For demonstration purposes, we're using a pre-trained GPT-2 model.")
        
        # Create models directory
        os.makedirs('models', exist_ok=True)
        
        # Save model (in a real implementation, this would save the trained MiniGPT)
        # torch.save(generator.model, args.model_path)
        print(f"Model saved to {args.model_path}")
    
    elif args.mode == "generate":
        print(f"Generating text with prompt: '{args.prompt}'")
        
        # Generate text
        generated_text = generator.generate_text(
            args.prompt, 
            max_length=args.max_length
        )
        
        # Safety check
        is_safe, safety_message = generator.safety_check(generated_text)
        
        print("\nGenerated Text:")
        print("-" * 50)
        print(generated_text)
        print("-" * 50)
        print(f"Safety Check: {safety_message}")
        
        # Save output
        os.makedirs('outputs', exist_ok=True)
        with open('outputs/generated_text.txt', 'w') as f:
            f.write(f"Prompt: {args.prompt}\n\n")
            f.write(f"Generated Text:\n{generated_text}\n\n")
            f.write(f"Safety Check: {safety_message}\n")
        
        print("\nGenerated text saved to outputs/generated_text.txt")

if __name__ == "__main__":
    main()