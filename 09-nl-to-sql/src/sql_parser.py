"""
SQL Parser and Generator Module for NL to SQL Generator
"""
import sqlparse
import re
from typing import Dict, List, Tuple, Any, Optional
import sqlite3

class SQLParser:
    def __init__(self):
        """Initialize SQL parser"""
        pass
    
    def parse_sql(self, sql_query: str) -> Dict[str, Any]:
        """
        Parse SQL query and extract components
        
        Parameters:
        sql_query (str): SQL query string
        
        Returns:
        dict: Parsed components of the SQL query
        """
        parsed = sqlparse.parse(sql_query)[0]
        
        components = {
            'query_type': None,
            'tables': [],
            'columns': [],
            'conditions': [],
            'joins': [],
            'group_by': [],
            'order_by': [],
            'limit': None
        }
        
        # Extract query type (SELECT, INSERT, UPDATE, DELETE)
        for token in parsed.tokens:
            if token.ttype is sqlparse.tokens.Keyword and token.value.upper() in ['SELECT', 'INSERT', 'UPDATE', 'DELETE']:
                components['query_type'] = token.value.upper()
                break
        
        # Extract tables
        components['tables'] = self._extract_tables(sql_query)
        
        # Extract columns
        components['columns'] = self._extract_columns(sql_query)
        
        # Extract conditions
        components['conditions'] = self._extract_conditions(sql_query)
        
        # Extract joins
        components['joins'] = self._extract_joins(sql_query)
        
        # Extract GROUP BY
        components['group_by'] = self._extract_group_by(sql_query)
        
        # Extract ORDER BY
        components['order_by'] = self._extract_order_by(sql_query)
        
        # Extract LIMIT
        components['limit'] = self._extract_limit(sql_query)
        
        return components
    
    def _extract_tables(self, sql_query: str) -> List[str]:
        """Extract table names from SQL query"""
        # Simple regex approach for demonstration
        # In practice, you would use a more sophisticated parser
        table_pattern = r'(?:FROM|JOIN)\s+(\w+)'
        tables = re.findall(table_pattern, sql_query, re.IGNORECASE)
        return list(set(tables))  # Remove duplicates
    
    def _extract_columns(self, sql_query: str) -> List[str]:
        """Extract column names from SQL query"""
        # This is a simplified approach
        # Extract SELECT clause
        select_match = re.search(r'SELECT\s+(.*?)\s+FROM', sql_query, re.IGNORECASE | re.DOTALL)
        if select_match:
            columns_str = select_match.group(1)
            # Handle * case
            if columns_str.strip() == '*':
                return ['*']
            # Split by comma and clean
            columns = [col.strip() for col in columns_str.split(',')]
            # Remove aliases
            cleaned_columns = []
            for col in columns:
                # Remove AS alias
                col = re.sub(r'\s+AS\s+\w+', '', col, flags=re.IGNORECASE)
                # Remove table prefixes
                col = re.sub(r'^\w+\.', '', col)
                cleaned_columns.append(col.strip())
            return cleaned_columns
        return []
    
    def _extract_conditions(self, sql_query: str) -> List[str]:
        """Extract WHERE conditions from SQL query"""
        where_match = re.search(r'WHERE\s+(.*?)(?:\s+GROUP BY|\s+ORDER BY|\s+LIMIT|$)', sql_query, re.IGNORECASE | re.DOTALL)
        if where_match:
            conditions_str = where_match.group(1)
            # Split by AND/OR
            conditions = re.split(r'\s+(?:AND|OR)\s+', conditions_str, flags=re.IGNORECASE)
            return [cond.strip() for cond in conditions]
        return []
    
    def _extract_joins(self, sql_query: str) -> List[Dict[str, str]]:
        """Extract JOIN clauses from SQL query"""
        join_pattern = r'(LEFT|RIGHT|INNER|FULL)?\s*JOIN\s+(\w+)\s+ON\s+([^JOIN]+?)(?=\s+(?:LEFT|RIGHT|INNER|FULL)?\s*JOIN|\s+WHERE|\s+GROUP BY|\s+ORDER BY|\s+LIMIT|$)'
        joins = re.findall(join_pattern, sql_query, re.IGNORECASE | re.DOTALL)
        
        join_list = []
        for join in joins:
            join_type = join[0] if join[0] else 'INNER'
            table = join[1]
            condition = join[2].strip()
            join_list.append({
                'type': join_type.upper(),
                'table': table,
                'condition': condition
            })
        
        return join_list
    
    def _extract_group_by(self, sql_query: str) -> List[str]:
        """Extract GROUP BY columns from SQL query"""
        group_match = re.search(r'GROUP BY\s+(.*?)(?:\s+ORDER BY|\s+LIMIT|$)', sql_query, re.IGNORECASE | re.DOTALL)
        if group_match:
            group_str = group_match.group(1)
            return [col.strip() for col in group_str.split(',')]
        return []
    
    def _extract_order_by(self, sql_query: str) -> List[Dict[str, str]]:
        """Extract ORDER BY columns from SQL query"""
        order_match = re.search(r'ORDER BY\s+(.*?)(?:\s+LIMIT|$)', sql_query, re.IGNORECASE | re.DOTALL)
        if order_match:
            order_str = order_match.group(1)
            order_parts = [part.strip() for part in order_str.split(',')]
            
            order_list = []
            for part in order_parts:
                if 'DESC' in part.upper():
                    column = part.replace('DESC', '').strip()
                    direction = 'DESC'
                else:
                    column = part.replace('ASC', '').strip()
                    direction = 'ASC'
                order_list.append({
                    'column': column,
                    'direction': direction
                })
            
            return order_list
        return []
    
    def _extract_limit(self, sql_query: str) -> Optional[int]:
        """Extract LIMIT value from SQL query"""
        limit_match = re.search(r'LIMIT\s+(\d+)', sql_query, re.IGNORECASE)
        if limit_match:
            return int(limit_match.group(1))
        return None

class SQLGenerator:
    def __init__(self):
        """Initialize SQL generator"""
        pass
    
    def generate_select_query(self, 
                            tables: List[str], 
                            columns: List[str] = None, 
                            conditions: List[str] = None, 
                            joins: List[Dict[str, str]] = None,
                            group_by: List[str] = None,
                            order_by: List[Dict[str, str]] = None,
                            limit: int = None) -> str:
        """
        Generate SELECT query from components
        
        Parameters:
        tables (list): List of table names
        columns (list): List of column names (default: ['*'])
        conditions (list): List of WHERE conditions
        joins (list): List of JOIN clauses
        group_by (list): List of GROUP BY columns
        order_by (list): List of ORDER BY columns with direction
        limit (int): LIMIT value
        
        Returns:
        str: Generated SQL query
        """
        if not tables:
            raise ValueError("At least one table must be specified")
        
        if columns is None:
            columns = ['*']
        
        # Start building query
        query = "SELECT " + ", ".join(columns)
        query += " FROM " + tables[0]
        
        # Add JOINs
        if joins:
            for join in joins:
                join_type = join.get('type', 'INNER')
                table = join.get('table')
                condition = join.get('condition')
                query += f" {join_type} JOIN {table} ON {condition}"
        
        # Add additional tables (if no joins specified)
        for table in tables[1:]:
            query += f", {table}"
        
        # Add WHERE conditions
        if conditions:
            query += " WHERE " + " AND ".join(conditions)
        
        # Add GROUP BY
        if group_by:
            query += " GROUP BY " + ", ".join(group_by)
        
        # Add ORDER BY
        if order_by:
            order_parts = []
            for order in order_by:
                column = order.get('column')
                direction = order.get('direction', 'ASC')
                order_parts.append(f"{column} {direction}")
            query += " ORDER BY " + ", ".join(order_parts)
        
        # Add LIMIT
        if limit:
            query += f" LIMIT {limit}"
        
        return query
    
    def validate_query(self, sql_query: str, db_path: str) -> Tuple[bool, Optional[str]]:
        """
        Validate SQL query syntax and execution
        
        Parameters:
        sql_query (str): SQL query to validate
        db_path (str): Path to SQLite database
        
        Returns:
        tuple: (is_valid, error_message)
        """
        try:
            conn = sqlite3.connect(db_path)
            cursor = conn.cursor()
            
            # Parse the query to check syntax
            parsed = sqlparse.parse(sql_query)
            if not parsed:
                return False, "Invalid SQL syntax"
            
            # Try executing the query (without returning results)
            cursor.execute(f"EXPLAIN QUERY PLAN {sql_query}")
            conn.close()
            
            return True, None
        except Exception as e:
            return False, str(e)

# Example usage
if __name__ == "__main__":
    # Example SQL query
    sample_query = """
    SELECT e.name, d.name as department, e.salary
    FROM employees e
    INNER JOIN departments d ON e.department_id = d.id
    WHERE e.salary > 50000
    ORDER BY e.salary DESC
    LIMIT 10
    """
    
    # Parse the query
    parser = SQLParser()
    components = parser.parse_sql(sample_query)
    
    print("Parsed SQL Components:")
    for key, value in components.items():
        print(f"{key}: {value}")
    
    # Generate a new query
    generator = SQLGenerator()
    new_query = generator.generate_select_query(
        tables=['employees', 'departments'],
        columns=['e.name', 'd.name', 'e.salary'],
        conditions=['e.salary > 50000'],
        joins=[{
            'type': 'INNER',
            'table': 'departments d',
            'condition': 'e.department_id = d.id'
        }],
        order_by=[{
            'column': 'e.salary',
            'direction': 'DESC'
        }],
        limit=10
    )
    
    print(f"\nGenerated SQL Query:\n{new_query}")
    
    # Validate the query
    is_valid, error = generator.validate_query(new_query, "sample.db")
    print(f"\nQuery Validation: {'Valid' if is_valid else 'Invalid'}")
    if error:
        print(f"Error: {error}")