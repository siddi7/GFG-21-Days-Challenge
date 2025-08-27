"""
Text-to-SQL Model Module using T5 Transformer
"""
import torch
import torch.nn as nn
from transformers import T5Tokenizer, T5ForConditionalGeneration
from typing import List, Dict, Tuple, Optional
import json
import sqlite3
import re

class TextToSQLModel:
    def __init__(self, model_name: str = "t5-small"):
        """
        Initialize Text-to-SQL model
        
        Parameters:
        model_name (str): Pre-trained T5 model name
        """
        self.model_name = model_name
        self.tokenizer = None
        self.model = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Load model and tokenizer
        self.load_model()
    
    def load_model(self):
        """Load pre-trained T5 model and tokenizer"""
        try:
            print(f"Loading {self.model_name} model...")
            self.tokenizer = T5Tokenizer.from_pretrained(self.model_name)
            self.model = T5ForConditionalGeneration.from_pretrained(self.model_name)
            self.model.to(self.device)
            self.model.eval()
            print(f"Model loaded successfully on {self.device}")
        except Exception as e:
            print(f"Error loading model: {e}")
            # Fallback to a simpler approach
            self.tokenizer = None
            self.model = None
    
    def preprocess_input(self, natural_language: str, schema_info: str) -> str:
        """
        Preprocess natural language input with schema information
        
        Parameters:
        natural_language (str): Natural language query
        schema_info (str): Database schema information
        
        Returns:
        str: Preprocessed input for the model
        """
        # Format input for T5
        input_text = f"translate English to SQL: {natural_language} | Database schema: {schema_info}"
        return input_text
    
    def generate_sql(self, natural_language: str, schema_info: str, max_length: int = 128) -> str:
        """
        Generate SQL query from natural language
        
        Parameters:
        natural_language (str): Natural language query
        schema_info (str): Database schema information
        max_length (int): Maximum length of generated SQL
        
        Returns:
        str: Generated SQL query
        """
        if not self.model or not self.tokenizer:
            # Fallback: rule-based approach for demonstration
            return self._rule_based_sql_generation(natural_language)
        
        # Preprocess input
        input_text = self.preprocess_input(natural_language, schema_info)
        
        # Tokenize input
        input_ids = self.tokenizer.encode(input_text, return_tensors="pt", max_length=512, truncation=True)
        input_ids = input_ids.to(self.device)
        
        # Generate SQL
        with torch.no_grad():
            outputs = self.model.generate(
                input_ids, 
                max_length=max_length, 
                num_beams=4, 
                early_stopping=True,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id
            )
        
        # Decode output
        sql_query = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Post-process SQL query
        sql_query = self._postprocess_sql(sql_query)
        
        return sql_query
    
    def _rule_based_sql_generation(self, natural_language: str) -> str:
        """
        Rule-based SQL generation for demonstration when model is not available
        
        Parameters:
        natural_language (str): Natural language query
        
        Returns:
        str: Generated SQL query
        """
        # Convert to lowercase for easier matching
        nl_lower = natural_language.lower()
        
        # Simple rule-based approach for demonstration
        if "all employees" in nl_lower or "employees" in nl_lower:
            if "department" in nl_lower:
                return "SELECT e.name, d.name as department FROM employees e JOIN departments d ON e.department_id = d.id"
            else:
                return "SELECT * FROM employees"
        
        if "all departments" in nl_lower or "departments" in nl_lower:
            return "SELECT * FROM departments"
        
        if "salary" in nl_lower and "greater than" in nl_lower:
            # Extract salary value
            salary_match = re.search(r'greater than (\d+)', nl_lower)
            if salary_match:
                salary = salary_match.group(1)
                return f"SELECT * FROM employees WHERE salary > {salary}"
        
        if "employee" in nl_lower and "name" in nl_lower:
            # Extract name
            name_match = re.search(r'employee name (\w+)', nl_lower)
            if name_match:
                name = name_match.group(1)
                return f"SELECT * FROM employees WHERE name = '{name}'"
        
        # Default query
        return "SELECT * FROM employees"
    
    def _postprocess_sql(self, sql_query: str) -> str:
        """
        Post-process generated SQL query
        
        Parameters:
        sql_query (str): Generated SQL query
        
        Returns:
        str: Cleaned SQL query
        """
        # Remove extra spaces
        sql_query = re.sub(r'\s+', ' ', sql_query).strip()
        
        # Ensure query ends with semicolon
        if not sql_query.endswith(';'):
            sql_query += ';'
        
        # Capitalize SQL keywords
        keywords = ['SELECT', 'FROM', 'WHERE', 'JOIN', 'INNER', 'LEFT', 'RIGHT', 'ON', 'ORDER', 'BY', 'GROUP', 'HAVING', 'LIMIT']
        for keyword in keywords:
            sql_query = re.sub(r'\b' + keyword.lower() + r'\b', keyword, sql_query, flags=re.IGNORECASE)
        
        return sql_query
    
    def fine_tune(self, training_data: List[Dict[str, str]], epochs: int = 3):
        """
        Fine-tune the model on text-to-SQL pairs
        
        Parameters:
        training_data (list): List of {"input": "natural language", "target": "sql query"} pairs
        epochs (int): Number of training epochs
        """
        if not self.model or not self.tokenizer:
            print("Model not loaded. Cannot fine-tune.")
            return
        
        print("Fine-tuning not implemented in this demonstration version.")
        print("In a full implementation, this would involve:")
        print("1. Preparing training data")
        print("2. Setting up optimizer and loss function")
        print("3. Training loop with gradient updates")
        print("4. Model saving")

class QueryOptimizer:
    def __init__(self):
        """Initialize query optimizer"""
        pass
    
    def suggest_indexes(self, sql_query: str, schema: Dict) -> List[str]:
        """
        Suggest database indexes for query optimization
        
        Parameters:
        sql_query (str): SQL query
        schema (dict): Database schema information
        
        Returns:
        list: Suggested index creation statements
        """
        suggestions = []
        
        # Parse query to identify WHERE and JOIN columns
        where_match = re.search(r'WHERE\s+(.*?)(?:\s+GROUP BY|\s+ORDER BY|\s+LIMIT|$)', sql_query, re.IGNORECASE | re.DOTALL)
        if where_match:
            conditions = where_match.group(1)
            # Simple extraction of column names
            columns = re.findall(r'(\w+\.\w+|\w+)', conditions)
            for col in columns:
                if '.' in col:
                    table, column = col.split('.')
                    suggestions.append(f"CREATE INDEX idx_{table}_{column} ON {table}({column});")
                else:
                    # Need to identify table for column
                    suggestions.append(f"Consider creating index on column: {col}")
        
        return suggestions
    
    def analyze_query_plan(self, sql_query: str, db_path: str) -> Dict:
        """
        Analyze query execution plan
        
        Parameters:
        sql_query (str): SQL query
        db_path (str): Path to SQLite database
        
        Returns:
        dict: Query plan analysis
        """
        try:
            conn = sqlite3.connect(db_path)
            cursor = conn.cursor()
            
            # Get query plan
            cursor.execute(f"EXPLAIN QUERY PLAN {sql_query}")
            plan = cursor.fetchall()
            
            conn.close()
            
            # Format plan
            plan_info = {
                'query': sql_query,
                'plan': []
            }
            
            for row in plan:
                plan_info['plan'].append({
                    'id': row[0],
                    'parent': row[1],
                    'not_used': row[2],
                    'details': row[3]
                })
            
            return plan_info
        except Exception as e:
            return {'error': str(e)}

# Example usage
if __name__ == "__main__":
    # Initialize model
    model = TextToSQLModel()
    
    # Sample schema information
    schema_info = """
    Table: employees
    Columns: id (INTEGER), name (TEXT), department_id (INTEGER), salary (REAL)
    
    Table: departments
    Columns: id (INTEGER), name (TEXT), location (TEXT)
    """
    
    # Test queries
    test_queries = [
        "Find all employees",
        "Show employees with salary greater than 50000",
        "List all departments",
        "Get employees and their department names"
    ]
    
    print("Text-to-SQL Generation Examples:")
    print("=" * 50)
    
    for query in test_queries:
        sql = model.generate_sql(query, schema_info)
        print(f"Natural Language: {query}")
        print(f"Generated SQL: {sql}")
        print("-" * 30)