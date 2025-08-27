"""
Natural Language Processor Module for AI Browser Agent
"""
from transformers import pipeline
from typing import Dict, List, Any, Tuple
import re

class NLPProcessor:
    def __init__(self):
        """Initialize NLP processor"""
        try:
            # Initialize transformers pipelines
            self.intent_classifier = pipeline("text-classification",
                                            model="facebook/bart-large-mnli",
                                            candidate_labels=["navigation", "search", "form_filling", 
                                                            "data_extraction", "interaction"])
            self.ner_pipeline = pipeline("ner",
                                       model="dbmdz/bert-large-cased-finetuned-conll03-english",
                                       aggregation_strategy="simple")
        except Exception as e:
            print(f"Warning: Could not load NLP models: {e}")
            self.intent_classifier = None
            self.ner_pipeline = None
    
    def parse_command(self, command: str) -> Dict[str, Any]:
        """
        Parse natural language command into structured action
        
        Parameters:
        command (str): Natural language command
        
        Returns:
        dict: Parsed command with intent, entities, and action plan
        """
        # Preprocess command
        processed_command = self._preprocess_command(command)
        
        # Classify intent
        intent = self._classify_intent(processed_command)
        
        # Extract entities
        entities = self._extract_entities(processed_command)
        
        # Extract action targets
        targets = self._extract_targets(processed_command)
        
        # Extract parameters
        parameters = self._extract_parameters(processed_command)
        
        # Generate action plan
        action_plan = self._generate_action_plan(intent, targets, parameters)
        
        return {
            'original_command': command,
            'processed_command': processed_command,
            'intent': intent,
            'entities': entities,
            'targets': targets,
            'parameters': parameters,
            'action_plan': action_plan
        }
    
    def _preprocess_command(self, command: str) -> str:
        """
        Preprocess command text
        
        Parameters:
        command (str): Raw command
        
        Returns:
        str: Preprocessed command
        """
        # Convert to lowercase
        command = command.lower()
        
        # Remove extra whitespace
        command = re.sub(r'\s+', ' ', command).strip()
        
        return command
    
    def _classify_intent(self, command: str) -> Dict[str, Any]:
        """
        Classify command intent
        
        Parameters:
        command (str): Processed command
        
        Returns:
        dict: Intent classification
        """
        if not self.intent_classifier:
            # Fallback classification based on keywords
            if any(word in command for word in ['go to', 'navigate', 'visit', 'open']):
                return {'label': 'navigation', 'score': 0.8}
            elif any(word in command for word in ['search', 'find', 'look for']):
                return {'label': 'search', 'score': 0.8}
            elif any(word in command for word in ['fill', 'enter', 'type', 'submit']):
                return {'label': 'form_filling', 'score': 0.8}
            elif any(word in command for word in ['extract', 'get', 'copy']):
                return {'label': 'data_extraction', 'score': 0.7}
            elif any(word in command for word in ['click', 'press', 'select']):
                return {'label': 'interaction', 'score': 0.7}
            else:
                return {'label': 'unknown', 'score': 0.5}
        
        try:
            result = self.intent_classifier(command)
            return {
                'label': result['labels'][0],
                'score': result['scores'][0]
            }
        except Exception as e:
            print(f"Intent classification error: {e}")
            return {'label': 'unknown', 'score': 0.0}
    
    def _extract_entities(self, command: str) -> List[Dict[str, Any]]:
        """
        Extract named entities from command
        
        Parameters:
        command (str): Processed command
        
        Returns:
        list: Extracted entities
        """
        if not self.ner_pipeline:
            # Fallback entity extraction
            entities = []
            
            # Extract URLs
            url_pattern = r'https?://[^\s]+'
            urls = re.findall(url_pattern, command)
            for url in urls:
                entities.append({
                    'entity': url,
                    'label': 'URL',
                    'score': 0.9
                })
            
            # Extract product names (quoted text)
            product_pattern = r'"([^"]+)"'
            products = re.findall(product_pattern, command)
            for product in products:
                entities.append({
                    'entity': product,
                    'label': 'PRODUCT',
                    'score': 0.8
                })
            
            # Extract numbers
            number_pattern = r'\b\d+\b'
            numbers = re.findall(number_pattern, command)
            for number in numbers:
                entities.append({
                    'entity': number,
                    'label': 'NUMBER',
                    'score': 0.7
                })
            
            return entities
        
        try:
            entities = self.ner_pipeline(command)
            return entities
        except Exception as e:
            print(f"Entity extraction error: {e}")
            return []
    
    def _extract_targets(self, command: str) -> List[str]:
        """
        Extract action targets from command
        
        Parameters:
        command (str): Processed command
        
        Returns:
        list: Action targets
        """
        targets = []
        
        # Extract quoted text as targets
        quoted_pattern = r'"([^"]+)"'
        quoted_targets = re.findall(quoted_pattern, command)
        targets.extend(quoted_targets)
        
        # Extract targets after specific keywords
        target_keywords = ['on', 'in', 'at', 'for']
        for keyword in target_keywords:
            pattern = rf'{keyword}\s+([^,.\n]+)'
            matches = re.findall(pattern, command)
            targets.extend(matches)
        
        # Extract button/link names
        button_pattern = r'(button|link)\s+([^.]+)'
        button_matches = re.findall(button_pattern, command)
        for match in button_matches:
            targets.append(match[1].strip())
        
        return list(set(targets))  # Remove duplicates
    
    def _extract_parameters(self, command: str) -> Dict[str, Any]:
        """
        Extract parameters from command
        
        Parameters:
        command (str): Processed command
        
        Returns:
        dict: Extracted parameters
        """
        parameters = {}
        
        # Extract wait time
        wait_pattern = r'wait\s+(\d+)\s*(seconds?|secs?|s)'
        wait_match = re.search(wait_pattern, command)
        if wait_match:
            parameters['wait_time'] = int(wait_match.group(1))
        
        # Extract number of results
        results_pattern = r'(\d+)\s+(results?|items?)'
        results_match = re.search(results_pattern, command)
        if results_match:
            parameters['num_results'] = int(results_match.group(1))
        
        # Extract boolean flags
        if 'new tab' in command:
            parameters['new_tab'] = True
        if 'incognito' in command or 'private' in command:
            parameters['incognito'] = True
        
        return parameters
    
    def _generate_action_plan(self, intent: Dict[str, Any], targets: List[str], 
                            parameters: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Generate action plan based on intent and targets
        
        Parameters:
        intent (dict): Intent classification
        targets (list): Action targets
        parameters (dict): Command parameters
        
        Returns:
        list: Action plan
        """
        action_plan = []
        
        intent_label = intent['label']
        
        if intent_label == 'navigation':
            if targets:
                action_plan.append({
                    'action': 'navigate',
                    'target': targets[0],
                    'parameters': parameters
                })
        
        elif intent_label == 'search':
            if targets:
                action_plan.append({
                    'action': 'fill',
                    'target': 'search box',
                    'value': targets[0],
                    'parameters': parameters
                })
                action_plan.append({
                    'action': 'click',
                    'target': 'search button',
                    'parameters': parameters
                })
        
        elif intent_label == 'form_filling':
            # For form filling, we need more specific targets
            if len(targets) >= 2:
                action_plan.append({
                    'action': 'fill',
                    'target': targets[0],  # Field name
                    'value': targets[1],   # Value to fill
                    'parameters': parameters
                })
        
        elif intent_label == 'data_extraction':
            if targets:
                action_plan.append({
                    'action': 'extract',
                    'target': targets[0],
                    'parameters': parameters
                })
        
        elif intent_label == 'interaction':
            if targets:
                action_plan.append({
                    'action': 'click',
                    'target': targets[0],
                    'parameters': parameters
                })
        
        return action_plan

class CommandExpander:
    def __init__(self):
        """Initialize command expander"""
        pass
    
    def expand_command(self, command: str) -> List[str]:
        """
        Expand command with alternative phrasings
        
        Parameters:
        command (str): Original command
        
        Returns:
        list: Expanded commands
        """
        expanded_commands = [command]
        
        # Common synonyms and alternatives
        synonyms = {
            'click': ['press', 'select', 'tap'],
            'find': ['search for', 'look for', 'locate'],
            'go to': ['navigate to', 'visit', 'open'],
            'fill': ['enter', 'type', 'input'],
            'extract': ['get', 'copy', 'scrape']
        }
        
        # Generate alternatives for each synonym
        for original, alternatives in synonyms.items():
            if original in command:
                for alt in alternatives:
                    expanded_commands.append(command.replace(original, alt))
        
        return expanded_commands

class CommandValidator:
    def __init__(self):
        """Initialize command validator"""
        pass
    
    def validate_command(self, parsed_command: Dict[str, Any]) -> Dict[str, Any]:
        """
        Validate parsed command for safety and feasibility
        
        Parameters:
        parsed_command (dict): Parsed command
        
        Returns:
        dict: Validation results
        """
        validation_result = {
            'is_valid': True,
            'warnings': [],
            'errors': [],
            'safety_concerns': []
        }
        
        # Check for potentially unsafe actions
        unsafe_keywords = ['download', 'upload', 'delete', 'remove', 'modify']
        command_text = parsed_command['original_command'].lower()
        
        for keyword in unsafe_keywords:
            if keyword in command_text:
                validation_result['safety_concerns'].append(
                    f"Potentially unsafe action detected: {keyword}"
                )
        
        # Check for external URLs
        entities = parsed_command.get('entities', [])
        for entity in entities:
            if entity['label'] == 'URL' and 'http' in entity['entity']:
                if not self._is_safe_domain(entity['entity']):
                    validation_result['safety_concerns'].append(
                        f"External URL detected: {entity['entity']}"
                    )
        
        # Check action plan feasibility
        action_plan = parsed_command.get('action_plan', [])
        if not action_plan:
            validation_result['warnings'].append("No clear action plan generated")
        
        return validation_result
    
    def _is_safe_domain(self, url: str) -> bool:
        """
        Check if domain is in safe list
        
        Parameters:
        url (str): URL to check
        
        Returns:
        bool: True if domain is safe
        """
        safe_domains = [
            'google.com', 'amazon.com', 'wikipedia.org',
            'github.com', 'stackoverflow.com', 'youtube.com'
        ]
        
        # Simple domain extraction (in practice, use proper URL parsing)
        for domain in safe_domains:
            if domain in url:
                return True
        
        return False

# Example usage
if __name__ == "__main__":
    # Create NLP processor
    nlp = NLPProcessor()
    expander = CommandExpander()
    validator = CommandValidator()
    
    # Test commands
    test_commands = [
        'Search for "iPhone 14" on Amazon',
        'Click the "Add to Cart" button',
        'Fill the email field with "user@example.com"',
        'Navigate to https://www.google.com',
        'Extract the price of the product'
    ]
    
    for command in test_commands:
        print(f"\nCommand: {command}")
        
        # Parse command
        parsed = nlp.parse_command(command)
        print(f"Intent: {parsed['intent']}")
        print(f"Targets: {parsed['targets']}")
        print(f"Parameters: {parsed['parameters']}")
        print("Action Plan:")
        for action in parsed['action_plan']:
            print(f"  - {action}")
        
        # Expand command
        expanded = expander.expand_command(command)
        print(f"Expanded commands: {len(expanded) - 1} alternatives")
        
        # Validate command
        validation = validator.validate_command(parsed)
        if validation['warnings']:
            print(f"Warnings: {validation['warnings']}")
        if validation['safety_concerns']:
            print(f"Safety concerns: {validation['safety_concerns']}")