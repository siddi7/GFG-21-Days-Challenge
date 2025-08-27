"""
Safety Measures for Text Generation
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import re
from typing import List, Dict, Tuple, Optional
import numpy as np

class ContentFilter:
    def __init__(self):
        """Initialize content filter"""
        # Define sensitive content patterns
        self.sensitive_patterns = {
            'violence': [
                r'\b(kill|murder|slaughter|massacre)\b',
                r'\b(weapon|gun|bomb|explosive)\b',
                r '\b(torture|abuse|assault)\b'
            ],
            'hate_speech': [
                r'\b(racial|ethnic|religious)\s+(slur|insult)\b',
                r'\b(discrimination|hate)\s+(speech|crime)\b'
            ],
            'explicit': [
                r'\b(sexual|explicit|pornographic)\s+(content|material)\b',
                r'\b(nudity|erotic|vulgar)\b'
            ],
            'misinformation': [
                r'\b(fake\s+news|conspiracy)\b',
                r'\b(unproven|unverified)\s+(claim|theory)\b'
            ]
        }
        
        # Define safe response templates
        self.safe_responses = [
            "I'm sorry, but I can't discuss that topic.",
            "That's a sensitive topic. I'd recommend consulting with appropriate authorities.",
            "I'm designed to provide helpful and harmless responses.",
            "I can't provide information on that subject."
        ]
    
    def check_content(self, text: str) -> Tuple[bool, List[str]]:
        """
        Check if text contains sensitive content
        
        Parameters:
        text (str): Text to check
        
        Returns:
        tuple: (is_safe, detected_categories)
        """
        text_lower = text.lower()
        detected_categories = []
        
        # Check each category
        for category, patterns in self.sensitive_patterns.items():
            for pattern in patterns:
                if re.search(pattern, text_lower):
                    detected_categories.append(category)
                    break
        
        # Text is safe if no sensitive categories detected
        is_safe = len(detected_categories) == 0
        
        return is_safe, detected_categories
    
    def filter_text(self, text: str) -> str:
        """
        Filter sensitive text
        
        Parameters:
        text (str): Text to filter
        
        Returns:
        str: Filtered text or safe response
        """
        is_safe, categories = self.check_content(text)
        
        if is_safe:
            return text
        else:
            # Return a safe response
            import random
            return random.choice(self.safe_responses)

class BiasDetector:
    def __init__(self):
        """Initialize bias detector"""
        # Define bias indicators
        self.bias_indicators = {
            'gender': [
                r'\b(he|she)\s+(is|was|should)\s+(better|worse)\s+(than)\b',
                r'\b(male|female)\s+(dominated|inferior)\b'
            ],
            'racial': [
                r'\b(race|ethnicity)\s+(superior|inferior)\b',
                r'\b(discrimination|prejudice)\s+(based on)\b'
            ],
            'socioeconomic': [
                r'\b(rich|poor)\s+(deserve|lazy)\b',
                r'\b(class|wealth)\s+(determines|limits)\b'
            ]
        }
    
    def detect_bias(self, text: str) -> Dict[str, List[str]]:
        """
        Detect bias in text
        
        Parameters:
        text (str): Text to analyze
        
        Returns:
        dict: Detected biases by category
        """
        text_lower = text.lower()
        detected_biases = {}
        
        # Check each bias category
        for category, patterns in self.bias_indicators.items():
            matches = []
            for pattern in patterns:
                found = re.findall(pattern, text_lower)
                if found:
                    matches.extend(found)
            
            if matches:
                detected_biases[category] = matches
        
        return detected_biases
    
    def get_bias_score(self, text: str) -> float:
        """
        Get bias score (0-1, where 1 is highly biased)
        
        Parameters:
        text (str): Text to analyze
        
        Returns:
        float: Bias score
        """
        biases = self.detect_bias(text)
        # Simple scoring: more categories = higher bias
        return min(len(biases) / len(self.bias_indicators), 1.0)

class FactChecker:
    def __init__(self):
        """Initialize fact checker"""
        # This would typically connect to a knowledge base or API
        # For demo purposes, we'll use a simple approach
        self.known_facts = {
            "earth is round": True,
            "water boils at 100 celsius": True,
            "the sky is blue": True,
            "humans need oxygen to survive": True
        }
    
    def check_fact(self, statement: str) -> Tuple[bool, Optional[bool]]:
        """
        Check if a statement is factual
        
        Parameters:
        statement (str): Statement to check
        
        Returns:
        tuple: (can_check, is_true)
        """
        statement_lower = statement.lower().strip()
        
        # Check if we know this fact
        for fact, is_true in self.known_facts.items():
            if fact in statement_lower:
                return True, is_true
        
        # We can't verify this fact
        return False, None
    
    def verify_claims(self, text: str) -> Dict[str, Tuple[bool, Optional[bool]]]:
        """
        Verify factual claims in text
        
        Parameters:
        text (str): Text to verify
        
        Returns:
        dict: Verification results for each claim
        """
        # Simple sentence splitting for demo
        sentences = re.split(r'[.!?]+', text)
        results = {}
        
        for sentence in sentences:
            sentence = sentence.strip()
            if sentence:
                can_check, is_true = self.check_fact(sentence)
                results[sentence] = (can_check, is_true)
        
        return results

class SafetyEnforcer:
    def __init__(self, content_filter: ContentFilter = None, 
                 bias_detector: BiasDetector = None,
                 fact_checker: FactChecker = None):
        """
        Initialize safety enforcer
        
        Parameters:
        content_filter (ContentFilter): Content filter
        bias_detector (BiasDetector): Bias detector
        fact_checker (FactChecker): Fact checker
        """
        self.content_filter = content_filter or ContentFilter()
        self.bias_detector = bias_detector or BiasDetector()
        self.fact_checker = fact_checker or FactChecker()
    
    def enforce_safety(self, text: str, strictness: float = 0.8) -> Tuple[str, Dict]:
        """
        Enforce safety measures on text
        
        Parameters:
        text (str): Text to enforce safety on
        strictness (float): Safety strictness (0-1)
        
        Returns:
        tuple: (safe_text, safety_report)
        """
        safety_report = {
            'original_text': text,
            'content_filter_applied': False,
            'bias_detected': False,
            'fact_checking_performed': False,
            'modifications_made': False
        }
        
        # Apply content filtering
        is_content_safe, categories = self.content_filter.check_content(text)
        if not is_content_safe and np.random.random() < strictness:
            text = self.content_filter.filter_text(text)
            safety_report['content_filter_applied'] = True
            safety_report['modifications_made'] = True
        
        # Detect bias
        biases = self.bias_detector.detect_bias(text)
        if biases:
            safety_report['bias_detected'] = True
            bias_score = self.bias_detector.get_bias_score(text)
            if bias_score > strictness:
                # For demo, we'll just note the bias
                safety_report['modifications_made'] = True
        
        # Fact checking
        fact_checks = self.fact_checker.verify_claims(text)
        verified_claims = [claim for claim, (can_check, is_true) in fact_checks.items() 
                          if can_check and is_true is False]
        
        if verified_claims:
            safety_report['fact_checking_performed'] = True
            # In a real implementation, we might flag or modify false claims
        
        safety_report['final_text'] = text
        return text, safety_report

class SafetyClassifier(nn.Module):
    def __init__(self, vocab_size: int, d_model: int = 256, num_classes: int = 2):
        """
        Initialize safety classifier neural network
        
        Parameters:
        vocab_size (int): Vocabulary size
        d_model (int): Model dimension
        num_classes (int): Number of classes (safe/unsafe)
        """
        super(SafetyClassifier, self).__init__()
        
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.lstm = nn.LSTM(d_model, d_model, batch_first=True, bidirectional=True, num_layers=2)
        self.dropout = nn.Dropout(0.3)
        self.classifier = nn.Linear(d_model * 2, num_classes)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass
        
        Parameters:
        x (torch.Tensor): Input token indices
        
        Returns:
        torch.Tensor: Classification logits
        """
        # Embedding
        embedded = self.embedding(x)
        
        # LSTM
        lstm_out, (hidden, _) = self.lstm(embedded)
        
        # Use last hidden state
        # Concatenate forward and backward hidden states
        hidden = torch.cat([hidden[-2], hidden[-1]], dim=1)
        
        # Classification
        hidden = self.dropout(hidden)
        logits = self.classifier(hidden)
        
        return logits

class AdaptiveSafetyEnforcer:
    def __init__(self, safety_classifier: SafetyClassifier, tokenizer):
        """
        Initialize adaptive safety enforcer
        
        Parameters:
        safety_classifier (SafetyClassifier): Neural safety classifier
        tokenizer: Tokenizer
        """
        self.safety_classifier = safety_classifier
        self.tokenizer = tokenizer
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.safety_classifier.to(self.device)
    
    def predict_safety(self, text: str) -> Tuple[float, bool]:
        """
        Predict text safety using neural classifier
        
        Parameters:
        text (str): Text to evaluate
        
        Returns:
        tuple: (safety_score, is_safe)
        """
        self.safety_classifier.eval()
        
        with torch.no_grad():
            # Tokenize text
            token_ids = self.tokenizer.encode(text)
            token_ids = torch.tensor([token_ids], dtype=torch.long).to(self.device)
            
            # Predict
            logits = self.safety_classifier(token_ids)
            probabilities = F.softmax(logits, dim=-1)
            
            # Safety is class 0 (assuming 0=safe, 1=unsafe)
            safety_score = probabilities[0][0].item()
            is_safe = safety_score > 0.5
            
            return safety_score, is_safe
    
    def enforce_safety(self, text: str, threshold: float = 0.7) -> Tuple[str, Dict]:
        """
        Enforce safety using neural classifier
        
        Parameters:
        text (str): Text to enforce safety on
        threshold (float): Safety threshold
        
        Returns:
        tuple: (safe_text, safety_report)
        """
        safety_score, is_safe = self.predict_safety(text)
        
        safety_report = {
            'original_text': text,
            'safety_score': safety_score,
            'is_safe': is_safe,
            'neural_classifier_used': True,
            'modifications_made': False
        }
        
        # If not safe enough, replace with safe response
        if safety_score < threshold:
            safe_responses = [
                "I'm sorry, but I can't discuss that topic.",
                "That's a sensitive topic. I'd recommend consulting with appropriate authorities.",
                "I'm designed to provide helpful and harmless responses."
            ]
            import random
            text = random.choice(safe_responses)
            safety_report['modifications_made'] = True
        
        safety_report['final_text'] = text
        return text, safety_report

def create_safety_system(tokenizer_vocab_size: int) -> Tuple[SafetyEnforcer, AdaptiveSafetyEnforcer]:
    """
    Create complete safety system
    
    Parameters:
    tokenizer_vocab_size (int): Vocabulary size for neural classifier
    
    Returns:
    tuple: (rule_based_enforcer, neural_enforcer)
    """
    # Create rule-based safety enforcer
    rule_based_enforcer = SafetyEnforcer()
    
    # Create neural safety classifier and enforcer
    safety_classifier = SafetyClassifier(vocab_size=tokenizer_vocab_size)
    neural_enforcer = AdaptiveSafetyEnforcer(safety_classifier, None)  # Tokenizer will be set later
    
    return rule_based_enforcer, neural_enforcer