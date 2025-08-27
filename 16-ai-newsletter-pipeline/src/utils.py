"""
Utility Functions for AI Newsletter Pipeline
"""
from typing import Dict, Any, List
import json
import csv
import os
import pandas as pd
from datetime import datetime

def load_subscribers(filepath: str) -> List[Dict[str, Any]]:
    """
    Load subscribers from CSV file
    
    Parameters:
    filepath (str): Path to CSV file
    
    Returns:
    list: List of subscriber dictionaries
    """
    try:
        # Try to load as CSV
        df = pd.read_csv(filepath)
        subscribers = df.to_dict('records')
        return subscribers
    except Exception as e:
        print(f"Error loading subscribers from {filepath}: {e}")
        # Return sample subscribers if file loading fails
        return generate_sample_subscribers()

def generate_sample_subscribers(count: int = 10) -> List[Dict[str, Any]]:
    """
    Generate sample subscribers for testing
    
    Parameters:
    count (int): Number of sample subscribers to generate
    
    Returns:
    list: List of sample subscriber dictionaries
    """
    sample_subscribers = []
    
    # Sample data
    names = ["John Doe", "Jane Smith", "Bob Johnson", "Alice Williams", 
             "Charlie Brown", "Diana Prince", "Eve Adams", "Frank Miller",
             "Grace Lee", "Henry Davis"]
    
    emails = [f"user{i}@example.com" for i in range(1, 11)]
    
    preferences = [
        "technology,ai,python",
        "data_science,machine_learning,python",
        "web_development,javascript,react",
        "ai,deep_learning,computer_vision",
        "python,data_science,ai",
        "machine_learning,neural_networks,nlp",
        "web_development,css,html",
        "cloud_computing,devops,docker",
        "mobile_development,flutter,react_native",
        "cybersecurity,encryption,privacy"
    ]
    
    for i in range(min(count, len(names))):
        subscriber = {
            "email": emails[i] if i < len(emails) else f"user{i}@example.com",
            "name": names[i] if i < len(names) else f"User {i}",
            "preferences": preferences[i] if i < len(preferences) else "technology",
            "subscription_date": (datetime.now() - pd.Timedelta(days=i*30)).strftime("%Y-%m-%d"),
            "last_engagement": (datetime.now() - pd.Timedelta(days=i*7)).strftime("%Y-%m-%d")
        }
        sample_subscribers.append(subscriber)
    
    return sample_subscribers

def save_json(data: Any, filepath: str) -> None:
    """
    Save data to JSON file
    
    Parameters:
    data (any): Data to save
    filepath (str): Path to save file
    """
    # Create directory if it doesn't exist
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False, default=str)

def load_json(filepath: str) -> Any:
    """
    Load data from JSON file
    
    Parameters:
    filepath (str): Path to load file
    
    Returns:
    any: Loaded data
    """
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)

def format_newsletter_report(newsletter_data: Dict[str, Any]) -> str:
    """
    Format newsletter data as readable report
    
    Parameters:
    newsletter_data (dict): Newsletter data
    
    Returns:
    str: Formatted report
    """
    report = f"""
AI Newsletter Pipeline Report
============================

Generated: {newsletter_data.get('generated_at', 'N/A')}

SUBSCRIBER INFORMATION
---------------------
Name: {newsletter_data.get('subscriber', {}).get('name', 'N/A')}
Email: {newsletter_data.get('subscriber', {}).get('email', 'N/A')}
Preferences: {newsletter_data.get('subscriber', {}).get('preferences', 'N/A')}

CONTENT STATISTICS
------------------
Total Articles Processed: {newsletter_data.get('content_stats', {}).get('total_articles', 0)}
Categories Covered: {len(newsletter_data.get('content_stats', {}).get('categories', []))}

PERSONALIZATION METRICS
----------------------
Preferences Used: {len(newsletter_data.get('personalization_metadata', {}).get('preferences_used', []))}
Engagement History: {newsletter_data.get('personalization_metadata', {}).get('engagement_history_count', 0)}

DISTRIBUTION RESULTS
--------------------
Success: {newsletter_data.get('distribution_result', {}).get('success', False)}
Message: {newsletter_data.get('distribution_result', {}).get('message', 'N/A')}
    """.strip()
    
    return report

def validate_email(email: str) -> bool:
    """
    Validate email address format
    
    Parameters:
    email (str): Email address to validate
    
    Returns:
    bool: True if valid, False otherwise
    """
    import re
    pattern = r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$'
    return re.match(pattern, email) is not None

def chunk_list(lst: List[Any], chunk_size: int) -> List[List[Any]]:
    """
    Split list into chunks
    
    Parameters:
    lst (list): List to chunk
    chunk_size (int): Size of each chunk
    
    Returns:
    list: List of chunks
    """
    for i in range(0, len(lst), chunk_size):
        yield lst[i:i + chunk_size]

def get_env_variable(var_name: str, default_value: Any = None) -> Any:
    """
    Get environment variable with default value
    
    Parameters:
    var_name (str): Environment variable name
    default_value (any): Default value if variable not found
    
    Returns:
    any: Environment variable value or default
    """
    return os.environ.get(var_name, default_value)