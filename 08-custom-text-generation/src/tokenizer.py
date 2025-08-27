"""
Custom Tokenizer Implementation
"""
import torch
import numpy as np
from typing import List, Dict, Union
from collections import Counter, OrderedDict
import json
import re

class BPETokenizer:
    def __init__(self, vocab_size: int = 50000):
        """
        Initialize BPE tokenizer
        
        Parameters:
        vocab_size (int): Target vocabulary size
        """
        self.vocab_size = vocab_size
        self.vocab = {}
        self.inv_vocab = {}
        self.merges = {}
        self.special_tokens = {
            '<PAD>': 0,
            '<UNK>': 1,
            '<BOS>': 2,
            '<EOS>': 3
        }
    
    def _get_stats(self, vocab: Dict[str, int]) -> Dict[tuple, int]:
        """
        Get pair statistics from vocabulary
        
        Parameters:
        vocab (dict): Vocabulary with frequencies
        
        Returns:
        dict: Pair frequencies
        """
        pairs = {}
        for word, freq in vocab.items():
            symbols = word.split()
            for i in range(len(symbols) - 1):
                pair = (symbols[i], symbols[i + 1])
                pairs[pair] = pairs.get(pair, 0) + freq
        return pairs
    
    def _merge_vocab(self, pair: tuple, vocab: Dict[str, int]) -> Dict[str, int]:
        """
        Merge vocabulary based on pair
        
        Parameters:
        pair (tuple): Pair to merge
        vocab (dict): Vocabulary to merge
        
        Returns:
        dict: Merged vocabulary
        """
        bigram = re.escape(' '.join(pair))
        pattern = re.compile(r'(?<!\S)' + bigram + r'(?!\S)')
        
        new_vocab = {}
        for word, freq in vocab.items():
            new_word = pattern.sub(''.join(pair), word)
            new_vocab[new_word] = freq
        return new_vocab
    
    def train(self, texts: List[str]):
        """
        Train BPE tokenizer
        
        Parameters:
        texts (list): List of training texts
        """
        print("Training BPE tokenizer...")
        
        # Preprocess texts
        processed_texts = []
        for text in texts:
            # Convert to lowercase and add spaces around punctuation
            text = re.sub(r'([.!?])', r' \1 ', text.lower())
            # Split into characters and add spaces
            chars = list(text)
            processed_text = ' '.join(chars) + ' </w>'  # Add end-of-word token
            processed_texts.append(processed_text)
        
        # Initialize vocabulary with characters
        vocab = Counter()
        for text in processed_texts:
            for word in text.split():
                vocab[word] += 1
        
        # Add special tokens to vocabulary
        for token, idx in self.special_tokens.items():
            self.vocab[token] = idx
        
        # Current vocabulary size (excluding special tokens)
        current_vocab_size = len(self.special_tokens)
        
        # Iteratively merge most frequent pairs
        while current_vocab_size < self.vocab_size:
            # Get pair statistics
            pairs = self._get_stats(vocab)
            
            # Stop if no more pairs
            if not pairs:
                break
            
            # Find most frequent pair
            best_pair = max(pairs, key=pairs.get)
            
            # Merge vocabulary
            vocab = self._merge_vocab(best_pair, vocab)
            
            # Store merge
            self.merges[best_pair] = current_vocab_size
            
            # Update vocabulary
            self.vocab[''.join(best_pair)] = current_vocab_size
            current_vocab_size += 1
            
            # Print progress
            if current_vocab_size % 1000 == 0:
                print(f"Vocabulary size: {current_vocab_size}")
        
        # Create inverse vocabulary
        self.inv_vocab = {v: k for k, v in self.vocab.items()}
        
        print(f"Training completed. Final vocabulary size: {len(self.vocab)}")
    
    def encode(self, text: str) -> List[int]:
        """
        Encode text to token IDs
        
        Parameters:
        text (str): Text to encode
        
        Returns:
        list: Token IDs
        """
        # Preprocess text
        text = re.sub(r'([.!?])', r' \1 ', text.lower())
        chars = list(text)
        processed_text = ' '.join(chars) + ' </w>'
        
        # Initialize tokens as characters
        tokens = processed_text.split()
        
        # Apply merges
        while len(tokens) > 1:
            # Find best pair to merge
            pairs = [(tokens[i], tokens[i + 1]) for i in range(len(tokens) - 1)]
            best_pair_idx = -1
            best_pair = None
            
            # Check pairs in order of merge priority
            for i, pair in enumerate(pairs):
                if pair in self.merges:
                    if best_pair is None or self.merges[pair] < self.merges.get(best_pair, float('inf')):
                        best_pair = pair
                        best_pair_idx = i
            
            # If no mergeable pairs, break
            if best_pair is None:
                break
            
            # Merge best pair
            tokens = (tokens[:best_pair_idx] + 
                     [''.join(best_pair)] + 
                     tokens[best_pair_idx + 2:])
        
        # Convert to token IDs
        token_ids = []
        for token in tokens:
            if token in self.vocab:
                token_ids.append(self.vocab[token])
            else:
                token_ids.append(self.special_tokens['<UNK>'])
        
        return token_ids
    
    def decode(self, token_ids: List[int]) -> str:
        """
        Decode token IDs to text
        
        Parameters:
        token_ids (list): Token IDs to decode
        
        Returns:
        str: Decoded text
        """
        # Convert token IDs to tokens
        tokens = []
        for token_id in token_ids:
            if token_id in self.inv_vocab:
                token = self.inv_vocab[token_id]
                # Remove end-of-word token
                token = token.replace('</w>', ' ')
                tokens.append(token)
            else:
                tokens.append('<UNK>')
        
        # Join tokens
        text = ''.join(tokens)
        
        # Postprocess text
        text = re.sub(r'\s+([.!?])', r'\1', text)  # Remove spaces before punctuation
        text = text.strip()
        
        return text
    
    def save(self, path: str):
        """
        Save tokenizer to file
        
        Parameters:
        path (str): Path to save tokenizer
        """
        tokenizer_data = {
            'vocab': self.vocab,
            'inv_vocab': self.inv_vocab,
            'merges': {str(k): v for k, v in self.merges.items()},
            'special_tokens': self.special_tokens,
            'vocab_size': self.vocab_size
        }
        
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(tokenizer_data, f, ensure_ascii=False, indent=2)
        
        print(f"Tokenizer saved to {path}")
    
    def load(self, path: str):
        """
        Load tokenizer from file
        
        Parameters:
        path (str): Path to load tokenizer from
        """
        with open(path, 'r', encoding='utf-8') as f:
            tokenizer_data = json.load(f)
        
        self.vocab = tokenizer_data['vocab']
        self.inv_vocab = tokenizer_data['inv_vocab']
        self.merges = {eval(k): v for k, v in tokenizer_data['merges'].items()}
        self.special_tokens = tokenizer_data['special_tokens']
        self.vocab_size = tokenizer_data['vocab_size']
        
        print(f"Tokenizer loaded from {path}")

class SimpleTokenizer:
    def __init__(self):
        """Initialize simple tokenizer"""
        self.vocab = {}
        self.inv_vocab = {}
        self.special_tokens = {
            '<PAD>': 0,
            '<UNK>': 1,
            '<BOS>': 2,
            '<EOS>': 3
        }
    
    def build_vocab(self, texts: List[str], max_vocab_size: int = 50000):
        """
        Build vocabulary from texts
        
        Parameters:
        texts (list): List of texts
        max_vocab_size (int): Maximum vocabulary size
        """
        print("Building vocabulary...")
        
        # Count word frequencies
        word_counts = Counter()
        for text in texts:
            # Simple tokenization by splitting on whitespace
            words = text.lower().split()
            word_counts.update(words)
        
        # Add special tokens
        for token, idx in self.special_tokens.items():
            self.vocab[token] = idx
        
        # Add most frequent words to vocabulary
        sorted_words = word_counts.most_common(max_vocab_size - len(self.special_tokens))
        for i, (word, _) in enumerate(sorted_words):
            self.vocab[word] = i + len(self.special_tokens)
        
        # Create inverse vocabulary
        self.inv_vocab = {v: k for k, v in self.vocab.items()}
        
        print(f"Vocabulary built with {len(self.vocab)} tokens")
    
    def encode(self, text: str) -> List[int]:
        """
        Encode text to token IDs
        
        Parameters:
        text (str): Text to encode
        
        Returns:
        list: Token IDs
        """
        # Simple tokenization
        words = text.lower().split()
        
        # Convert to token IDs
        token_ids = [self.special_tokens['<BOS>']]  # Add beginning token
        for word in words:
            if word in self.vocab:
                token_ids.append(self.vocab[word])
            else:
                token_ids.append(self.special_tokens['<UNK>'])
        token_ids.append(self.special_tokens['<EOS>'])  # Add end token
        
        return token_ids
    
    def decode(self, token_ids: List[int]) -> str:
        """
        Decode token IDs to text
        
        Parameters:
        token_ids (list): Token IDs to decode
        
        Returns:
        str: Decoded text
        """
        # Convert token IDs to words
        words = []
        for token_id in token_ids:
            if token_id in self.inv_vocab:
                word = self.inv_vocab[token_id]
                # Skip special tokens except for meaningful ones
                if word not in ['<PAD>', '<UNK>', '<BOS>', '<EOS>']:
                    words.append(word)
        
        # Join words
        text = ' '.join(words)
        return text
    
    def save(self, path: str):
        """
        Save tokenizer to file
        
        Parameters:
        path (str): Path to save tokenizer
        """
        tokenizer_data = {
            'vocab': self.vocab,
            'inv_vocab': self.inv_vocab,
            'special_tokens': self.special_tokens
        }
        
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(tokenizer_data, f, ensure_ascii=False, indent=2)
        
        print(f"Tokenizer saved to {path}")
    
    def load(self, path: str):
        """
        Load tokenizer from file
        
        Parameters:
        path (str): Path to load tokenizer from
        """
        with open(path, 'r', encoding='utf-8') as f:
            tokenizer_data = json.load(f)
        
        self.vocab = tokenizer_data['vocab']
        self.inv_vocab = tokenizer_data['inv_vocab']
        self.special_tokens = tokenizer_data['special_tokens']
        
        print(f"Tokenizer loaded from {path}")

def create_tokenizer(tokenizer_type: str = 'simple', vocab_size: int = 50000) -> Union[BPETokenizer, SimpleTokenizer]:
    """
    Create tokenizer
    
    Parameters:
    tokenizer_type (str): Type of tokenizer ('simple' or 'bpe')
    vocab_size (int): Vocabulary size
    
    Returns:
    tokenizer: Tokenizer instance
    """
    if tokenizer_type == 'bpe':
        return BPETokenizer(vocab_size=vocab_size)
    elif tokenizer_type == 'simple':
        return SimpleTokenizer()
    else:
        raise ValueError(f"Unsupported tokenizer type: {tokenizer_type}")