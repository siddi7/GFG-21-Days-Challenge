"""Main script for 09-nl-to-sql"""
import argparse
import os
import sys
from typing import Optional

# Add src directory to Python path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

# Import custom modules
from src.schema_understanding import DatabaseSchema, create_sample_database
from src.sql_parser import SQLParser, SQLGenerator
from src.text_to_sql_model import TextToSQLModel, QueryOptimizer

def main():
    print("Starting 09-nl-to-sql: Natural Language to SQL Generator...")
    
    # Set up argument parser
    parser = argparse.ArgumentParser(description="Natural Language to SQL Generator")
    parser.add_argument("--nl_query", type=str, help="Natural language query to convert to SQL")
    parser.add_argument("--sql_query", type=str, help="SQL query to validate")
    parser.add_argument("--validate", action="store_true", help="Validate SQL query")
    parser.add_argument("--db_path", type=str, default="sample.db", help="Path to SQLite database")
    
    args = parser.parse_args()
    
    # Create sample database if it doesn't exist
    if not os.path.exists(args.db_path):
        print(f"Creating sample database at {args.db_path}...")
        create_sample_database(args.db_path)
    
    # Load database schema
    print("Loading database schema...")
    schema = DatabaseSchema(args.db_path)
    
    if args.validate and args.sql_query:
        # Validate SQL query
        print(f"Validating SQL query: {args.sql_query}")
        generator = SQLGenerator()
        is_valid, error = generator.validate_query(args.sql_query, args.db_path)
        
        if is_valid:
            print("✓ SQL query is valid")
            
            # Analyze query plan
            optimizer = QueryOptimizer()
            plan = optimizer.analyze_query_plan(args.sql_query, args.db_path)
            print("\nQuery Plan Analysis:")
            if 'error' in plan:
                print(f"Error: {plan['error']}")
            else:
                for step in plan['plan']:
                    print(f"  {step['details']}")
            
            # Suggest indexes
            suggestions = optimizer.suggest_indexes(args.sql_query, schema.schema)
            if suggestions:
                print("\nIndex Suggestions:")
                for suggestion in suggestions:
                    print(f"  {suggestion}")
        else:
            print(f"✗ SQL query is invalid: {error}")
    
    elif args.nl_query:
        # Generate SQL from natural language
        print(f"Converting natural language to SQL: {args.nl_query}")
        
        # Get schema information as text
        schema_text = schema.schema_to_text()
        
        # Generate SQL
        model = TextToSQLModel()
        sql_query = model.generate_sql(args.nl_query, schema_text)
        
        print(f"Generated SQL: {sql_query}")
        
        # Validate generated SQL
        generator = SQLGenerator()
        is_valid, error = generator.validate_query(sql_query, args.db_path)
        
        if is_valid:
            print("✓ Generated SQL is valid")
        else:
            print(f"✗ Generated SQL is invalid: {error}")
    
    else:
        # Demonstration mode
        print("Running demonstration...")
        
        # Show schema
        print("\nDatabase Schema:")
        print(schema.schema_to_text())
        
        # Example natural language queries
        example_queries = [
            "Find all employees",
            "Show employees with salary greater than 70000",
            "List all departments",
            "Get employees and their department names"
        ]
        
        model = TextToSQLModel()
        generator = SQLGenerator()
        optimizer = QueryOptimizer()
        
        print("\nText-to-SQL Conversion Examples:")
        print("=" * 50)
        
        for query in example_queries:
            print(f"\nNatural Language: {query}")
            
            # Generate SQL
            schema_text = schema.schema_to_text()
            sql_query = model.generate_sql(query, schema_text)
            print(f"Generated SQL: {sql_query}")
            
            # Validate
            is_valid, error = generator.validate_query(sql_query, args.db_path)
            if is_valid:
                print("✓ Valid SQL")
                
                # Analyze query plan
                plan = optimizer.analyze_query_plan(sql_query, args.db_path)
                if 'error' not in plan:
                    print("Query Plan:")
                    for step in plan['plan'][:3]:  # Show first 3 steps
                        print(f"  {step['details']}")
            else:
                print(f"✗ Invalid SQL: {error}")

if __name__ == "__main__":
    main()