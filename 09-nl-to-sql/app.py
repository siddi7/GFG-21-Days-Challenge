"""
Streamlit Web App for NL to SQL Generator
"""
import streamlit as st
import os
import sys
import sqlite3
import pandas as pd

# Add src directory to Python path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

# Import custom modules
from src.schema_understanding import DatabaseSchema, create_sample_database
from src.text_to_sql_model import TextToSQLModel, QueryOptimizer
from src.sql_parser import SQLGenerator

# Page configuration
st.set_page_config(
    page_title="NL to SQL Generator",
    page_icon="🔍",
    layout="wide"
)

def init_database():
    """Initialize database"""
    db_path = "sample.db"
    if not os.path.exists(db_path):
        create_sample_database(db_path)
    return db_path

def load_sample_data(db_path):
    """Load sample data for display"""
    conn = sqlite3.connect(db_path)
    
    try:
        # Load employees data
        employees_df = pd.read_sql_query("SELECT * FROM employees", conn)
    except:
        employees_df = pd.DataFrame()
    
    try:
        # Load departments data
        departments_df = pd.read_sql_query("SELECT * FROM departments", conn)
    except:
        departments_df = pd.DataFrame()
    
    try:
        # Load projects data
        projects_df = pd.read_sql_query("SELECT * FROM projects", conn)
    except:
        projects_df = pd.DataFrame()
    
    conn.close()
    
    return employees_df, departments_df, projects_df

def main():
    st.title("🔍 Natural Language to SQL Generator")
    st.markdown("""
    This tool converts natural language queries into SQL statements using AI.
    Try asking questions about the sample database below!
    """)
    
    # Initialize database
    db_path = init_database()
    
    # Load schema
    schema = DatabaseSchema(db_path)
    
    # Create tabs
    tab1, tab2, tab3 = st.tabs(["Query Generator", "Database Schema", "Sample Data"])
    
    with tab1:
        st.header("Convert Natural Language to SQL")
        
        # Natural language input
        nl_query = st.text_input(
            "Enter your question in natural language:",
            placeholder="e.g., Find all employees in the Engineering department"
        )
        
        if st.button("Generate SQL") and nl_query:
            with st.spinner("Generating SQL query..."):
                try:
                    # Get schema information
                    schema_text = schema.schema_to_text()
                    
                    # Generate SQL
                    model = TextToSQLModel()
                    sql_query = model.generate_sql(nl_query, schema_text)
                    
                    # Display results
                    st.subheader("Generated SQL Query")
                    st.code(sql_query, language="sql")
                    
                    # Validate query
                    generator = SQLGenerator()
                    is_valid, error = generator.validate_query(sql_query, db_path)
                    
                    if is_valid:
                        st.success("✅ Generated SQL is valid")
                        
                        # Option to execute query
                        if st.checkbox("Execute Query and Show Results"):
                            try:
                                conn = sqlite3.connect(db_path)
                                result_df = pd.read_sql_query(sql_query, conn)
                                conn.close()
                                
                                st.subheader("Query Results")
                                st.dataframe(result_df)
                                
                                # Download button
                                csv = result_df.to_csv(index=False)
                                st.download_button(
                                    label="Download Results as CSV",
                                    data=csv,
                                    file_name="query_results.csv",
                                    mime="text/csv"
                                )
                            except Exception as e:
                                st.error(f"Error executing query: {str(e)}")
                        
                        # Query optimization suggestions
                        with st.expander("Query Optimization Suggestions"):
                            optimizer = QueryOptimizer()
                            
                            # Query plan analysis
                            plan = optimizer.analyze_query_plan(sql_query, db_path)
                            if 'error' not in plan:
                                st.subheader("Query Execution Plan")
                                for step in plan['plan']:
                                    st.write(f"• {step['details']}")
                            
                            # Index suggestions
                            suggestions = optimizer.suggest_indexes(sql_query, schema.schema)
                            if suggestions:
                                st.subheader("Index Suggestions")
                                for suggestion in suggestions:
                                    st.code(suggestion, language="sql")
                    else:
                        st.error(f"❌ Generated SQL is invalid: {error}")
                
                except Exception as e:
                    st.error(f"Error generating SQL: {str(e)}")
        
        # SQL Validator section
        st.markdown("---")
        st.header("SQL Query Validator")
        
        sql_query = st.text_area(
            "Enter SQL query to validate:",
            placeholder="SELECT * FROM employees;",
            height=100
        )
        
        if st.button("Validate SQL") and sql_query:
            with st.spinner("Validating SQL query..."):
                try:
                    generator = SQLGenerator()
                    is_valid, error = generator.validate_query(sql_query, db_path)
                    
                    if is_valid:
                        st.success("✅ SQL query is valid")
                        
                        # Query plan analysis
                        with st.expander("Query Execution Plan"):
                            optimizer = QueryOptimizer()
                            plan = optimizer.analyze_query_plan(sql_query, db_path)
                            
                            if 'error' not in plan:
                                for step in plan['plan']:
                                    st.write(f"• {step['details']}")
                            else:
                                st.write(plan['error'])
                    else:
                        st.error(f"❌ SQL query is invalid: {error}")
                
                except Exception as e:
                    st.error(f"Error validating SQL: {str(e)}")
    
    with tab2:
        st.header("Database Schema")
        st.markdown("Below is the schema of the sample database used for demonstration.")
        
        # Display schema as text
        schema_text = schema.schema_to_text()
        st.text_area("Schema Information", value=schema_text, height=400, disabled=True)
        
        # Display schema visually
        st.markdown("### Tables and Columns")
        
        for table_name in schema.get_table_names():
            with st.expander(f"Table: {table_name}"):
                # Table info
                st.markdown("**Columns:**")
                cols = schema.get_column_names(table_name)
                for col in cols:
                    col_info = schema.get_column_info(table_name, col)
                    pk_info = " (Primary Key)" if col_info['primary_key'] else ""
                    st.write(f"• {col} ({col_info['type']}){pk_info}")
                
                # Foreign keys
                fks = schema.get_foreign_keys(table_name)
                if fks:
                    st.markdown("**Foreign Keys:**")
                    for fk in fks:
                        st.write(f"• {fk['from_column']} → {fk['to_table']}.{fk['to_column']}")
                
                # Related tables
                related = schema.get_related_tables(table_name)
                if related:
                    st.markdown("**Related Tables:**")
                    st.write(", ".join(related))
    
    with tab3:
        st.header("Sample Data")
        st.markdown("Below is the sample data in the database.")
        
        # Load sample data
        employees_df, departments_df, projects_df = load_sample_data(db_path)
        
        if not employees_df.empty:
            st.subheader("Employees")
            st.dataframe(employees_df)
        
        if not departments_df.empty:
            st.subheader("Departments")
            st.dataframe(departments_df)
        
        if not projects_df.empty:
            st.subheader("Projects")
            st.dataframe(projects_df)
        
        # Database statistics
        st.markdown("### Database Statistics")
        stats = {
            "Employees": len(employees_df) if not employees_df.empty else 0,
            "Departments": len(departments_df) if not departments_df.empty else 0,
            "Projects": len(projects_df) if not projects_df.empty else 0,
            "Tables": len(schema.get_table_names())
        }
        st.write(stats)
    
    # Sidebar with information
    with st.sidebar:
        st.header("About")
        st.markdown("""
        This tool demonstrates natural language to SQL conversion using AI techniques.
        
        **Features:**
        • Converts natural language to SQL
        • Validates generated SQL queries
        • Shows query execution plans
        • Suggests database optimizations
        • Executes queries on sample data
        """)
        
        st.header("How to Use")
        st.markdown("""
        1. Enter a natural language question in the input box
        2. Click "Generate SQL"
        3. Review the generated SQL query
        4. Optionally execute the query to see results
        5. Use the validator to check your own SQL queries
        """)
        
        st.header("Sample Questions")
        sample_questions = [
            "Find all employees",
            "Show employees with salary greater than 70000",
            "List all departments",
            "Get employees and their department names",
            "Find projects in the Engineering department"
        ]
        
        for question in sample_questions:
            if st.button(question, key=f"sample_{question}"):
                st.session_state.nl_query = question
                st.experimental_rerun()

if __name__ == "__main__":
    main()