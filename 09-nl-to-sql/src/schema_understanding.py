"""
Schema Understanding Module for NL to SQL Generator
"""
import sqlite3
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Any
import json
import re

class DatabaseSchema:
    def __init__(self, db_path: str = None):
        """
        Initialize database schema
        
        Parameters:
        db_path (str): Path to SQLite database file
        """
        self.db_path = db_path
        self.schema = {}
        self.schema_embedding = {}
        self.foreign_keys = {}
        self.primary_keys = {}
        
        if db_path:
            self.load_schema_from_db()
    
    def load_schema_from_db(self):
        """Load schema information from SQLite database"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Get table names
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
        tables = cursor.fetchall()
        
        for table in tables:
            table_name = table[0]
            self.schema[table_name] = {}
            
            # Get column information
            cursor.execute(f"PRAGMA table_info({table_name});")
            columns = cursor.fetchall()
            
            for col in columns:
                col_name = col[1]
                col_type = col[2]
                is_pk = col[5]  # 1 if primary key, 0 otherwise
                
                self.schema[table_name][col_name] = {
                    'type': col_type,
                    'primary_key': bool(is_pk)
                }
                
                if is_pk:
                    if table_name not in self.primary_keys:
                        self.primary_keys[table_name] = []
                    self.primary_keys[table_name].append(col_name)
            
            # Get foreign key information
            cursor.execute(f"PRAGMA foreign_key_list({table_name});")
            fks = cursor.fetchall()
            
            for fk in fks:
                from_col = fk[3]
                to_table = fk[2]
                to_col = fk[4]
                
                if table_name not in self.foreign_keys:
                    self.foreign_keys[table_name] = []
                
                self.foreign_keys[table_name].append({
                    'from_column': from_col,
                    'to_table': to_table,
                    'to_column': to_col
                })
        
        conn.close()
    
    def get_table_names(self) -> List[str]:
        """Get all table names"""
        return list(self.schema.keys())
    
    def get_column_names(self, table_name: str) -> List[str]:
        """Get column names for a table"""
        if table_name in self.schema:
            return list(self.schema[table_name].keys())
        return []
    
    def get_column_info(self, table_name: str, column_name: str) -> Dict:
        """Get information about a specific column"""
        if table_name in self.schema and column_name in self.schema[table_name]:
            return self.schema[table_name][column_name]
        return {}
    
    def get_primary_keys(self, table_name: str) -> List[str]:
        """Get primary keys for a table"""
        return self.primary_keys.get(table_name, [])
    
    def get_foreign_keys(self, table_name: str) -> List[Dict]:
        """Get foreign keys for a table"""
        return self.foreign_keys.get(table_name, [])
    
    def get_related_tables(self, table_name: str) -> List[str]:
        """Get tables related to a given table through foreign keys"""
        related = set()
        
        # Tables this table references
        fks = self.get_foreign_keys(table_name)
        for fk in fks:
            related.add(fk['to_table'])
        
        # Tables that reference this table
        for t_name, fks in self.foreign_keys.items():
            for fk in fks:
                if fk['to_table'] == table_name:
                    related.add(t_name)
        
        return list(related)
    
    def schema_to_text(self) -> str:
        """Convert schema to text representation"""
        text = "Database Schema:\n"
        
        for table_name, columns in self.schema.items():
            text += f"\nTable: {table_name}\n"
            text += "Columns:\n"
            
            for col_name, col_info in columns.items():
                pk_info = " (PK)" if col_info['primary_key'] else ""
                text += f"  - {col_name}: {col_info['type']}{pk_info}\n"
            
            # Add foreign key information
            fks = self.get_foreign_keys(table_name)
            if fks:
                text += "Foreign Keys:\n"
                for fk in fks:
                    text += f"  - {fk['from_column']} -> {fk['to_table']}.{fk['to_column']}\n"
        
        return text
    
    def save_schema(self, file_path: str):
        """Save schema to JSON file"""
        schema_data = {
            'schema': self.schema,
            'foreign_keys': self.foreign_keys,
            'primary_keys': self.primary_keys
        }
        
        with open(file_path, 'w') as f:
            json.dump(schema_data, f, indent=2)
    
    def load_schema(self, file_path: str):
        """Load schema from JSON file"""
        with open(file_path, 'r') as f:
            schema_data = json.load(f)
        
        self.schema = schema_data.get('schema', {})
        self.foreign_keys = schema_data.get('foreign_keys', {})
        self.primary_keys = schema_data.get('primary_keys', {})

class SchemaEmbedder:
    def __init__(self):
        """Initialize schema embedder"""
        pass
    
    def embed_table_name(self, table_name: str) -> np.ndarray:
        """Create embedding for table name"""
        # Simple character-level embedding for demonstration
        # In practice, you would use a pre-trained model like BERT
        chars = [ord(c) for c in table_name.lower()]
        # Pad or truncate to fixed length
        fixed_length = 20
        if len(chars) < fixed_length:
            chars.extend([0] * (fixed_length - len(chars)))
        else:
            chars = chars[:fixed_length]
        
        return np.array(chars, dtype=np.float32)
    
    def embed_column_name(self, column_name: str) -> np.ndarray:
        """Create embedding for column name"""
        # Simple character-level embedding for demonstration
        chars = [ord(c) for c in column_name.lower()]
        # Pad or truncate to fixed length
        fixed_length = 20
        if len(chars) < fixed_length:
            chars.extend([0] * (fixed_length - len(chars)))
        else:
            chars = chars[:fixed_length]
        
        return np.array(chars, dtype=np.float32)
    
    def embed_schema(self, schema: DatabaseSchema) -> Dict[str, Any]:
        """Create embeddings for entire schema"""
        embeddings = {}
        
        for table_name in schema.get_table_names():
            table_embedding = {
                'table_name': self.embed_table_name(table_name),
                'columns': {}
            }
            
            for col_name in schema.get_column_names(table_name):
                table_embedding['columns'][col_name] = self.embed_column_name(col_name)
            
            embeddings[table_name] = table_embedding
        
        return embeddings

def create_sample_database(db_path: str):
    """Create a sample database for demonstration"""
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    # Create employees table
    cursor.execute('''
    CREATE TABLE employees (
        id INTEGER PRIMARY KEY,
        name TEXT NOT NULL,
        department_id INTEGER,
        salary REAL,
        hire_date DATE,
        FOREIGN KEY (department_id) REFERENCES departments (id)
    )
    ''')
    
    # Create departments table
    cursor.execute('''
    CREATE TABLE departments (
        id INTEGER PRIMARY KEY,
        name TEXT NOT NULL,
        location TEXT
    )
    ''')
    
    # Create projects table
    cursor.execute('''
    CREATE TABLE projects (
        id INTEGER PRIMARY KEY,
        name TEXT NOT NULL,
        department_id INTEGER,
        start_date DATE,
        end_date DATE,
        FOREIGN KEY (department_id) REFERENCES departments (id)
    )
    ''')
    
    # Insert sample data
    cursor.execute("INSERT INTO departments (id, name, location) VALUES (1, 'Engineering', 'New York')")
    cursor.execute("INSERT INTO departments (id, name, location) VALUES (2, 'Marketing', 'San Francisco')")
    cursor.execute("INSERT INTO departments (id, name, location) VALUES (3, 'Sales', 'Chicago')")
    
    cursor.execute("INSERT INTO employees (id, name, department_id, salary, hire_date) VALUES (1, 'John Doe', 1, 75000, '2020-01-15')")
    cursor.execute("INSERT INTO employees (id, name, department_id, salary, hire_date) VALUES (2, 'Jane Smith', 2, 65000, '2019-03-22')")
    cursor.execute("INSERT INTO employees (id, name, department_id, salary, hire_date) VALUES (3, 'Bob Johnson', 1, 80000, '2021-07-10')")
    cursor.execute("INSERT INTO employees (id, name, department_id, salary, hire_date) VALUES (4, 'Alice Brown', 3, 70000, '2020-11-05')")
    
    cursor.execute("INSERT INTO projects (id, name, department_id, start_date, end_date) VALUES (1, 'Website Redesign', 1, '2023-01-01', '2023-06-30')")
    cursor.execute("INSERT INTO projects (id, name, department_id, start_date, end_date) VALUES (2, 'Product Launch', 2, '2023-03-01', '2023-09-30')")
    
    conn.commit()
    conn.close()

if __name__ == "__main__":
    # Create sample database
    create_sample_database("sample.db")
    
    # Load schema
    schema = DatabaseSchema("sample.db")
    
    # Print schema
    print(schema.schema_to_text())
    
    # Create embeddings
    embedder = SchemaEmbedder()
    embeddings = embedder.embed_schema(schema)
    
    print("\nSchema embeddings created successfully!")