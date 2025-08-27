"""
Streamlit Web Interface for RAG-powered Knowledge Base Chatbot
"""
import streamlit as st
import json
from src.knowledge_base import KnowledgeBase, KnowledgeBaseManager
from src.conversation import ConversationManager

# Initialize session state
if 'kb' not in st.session_state:
    st.session_state.kb = KnowledgeBase("chroma_db")

if 'conv_manager' not in st.session_state:
    st.session_state.conv_manager = ConversationManager(st.session_state.kb)

if 'session_id' not in st.session_state:
    st.session_state.session_id = st.session_state.conv_manager.create_session()

# Page config
st.set_page_config(
    page_title="RAG Knowledge Base Chatbot",
    page_icon="🤖",
    layout="wide"
)

# Title
st.title("🤖 RAG-powered Knowledge Base Chatbot")
st.markdown("""
This chatbot uses Retrieval-Augmented Generation (RAG) to answer questions based on a knowledge base.
It retrieves relevant information and generates responses with citations.
""")

# Sidebar
with st.sidebar:
    st.header("⚙️ Configuration")
    
    # Knowledge base stats
    try:
        doc_count = st.session_state.kb.get_document_count()
        st.metric("Documents in KB", doc_count)
    except:
        st.metric("Documents in KB", "N/A")
    
    # Mode selection
    mode = st.radio("Mode", ["Chat", "Build Knowledge Base"])
    
    if mode == "Build Knowledge Base":
        st.header("🏗️ Build Knowledge Base")
        uploaded_file = st.file_uploader("Upload JSON knowledge base", type=["json"])
        
        if uploaded_file is not None:
            if st.button("Build Knowledge Base"):
                try:
                    # Save uploaded file
                    with open("temp_knowledge.json", "wb") as f:
                        f.write(uploaded_file.getbuffer())
                    
                    # Build knowledge base
                    kb_manager = KnowledgeBaseManager("chroma_db")
                    kb_manager.build_knowledge_base("temp_knowledge.json")
                    
                    # Update session state
                    st.session_state.kb = KnowledgeBase("chroma_db")
                    st.session_state.conv_manager = ConversationManager(st.session_state.kb)
                    st.session_state.session_id = st.session_state.conv_manager.create_session()
                    
                    st.success("Knowledge base built successfully!")
                    st.experimental_rerun()
                except Exception as e:
                    st.error(f"Error building knowledge base: {str(e)}")

# Main chat interface
if mode == "Chat":
    # Display chat history
    st.header("💬 Chat")
    
    # Clear history button
    if st.button("Clear History"):
        st.session_state.conv_manager.clear_history(st.session_state.session_id)
        st.experimental_rerun()
    
    # Display conversation history
    history = st.session_state.conv_manager.get_history(st.session_state.session_id)
    
    for message in history:
        if message["role"] == "user":
            with st.chat_message("user"):
                st.write(message["content"])
        else:
            with st.chat_message("assistant"):
                st.write(message["content"])
                
                # Display citations if available
                if "citations" in message:
                    with st.expander("Sources"):
                        for i, citation in enumerate(message["citations"], 1):
                            st.markdown(f"**{i}. {citation['source']}**")
                            st.markdown(f"> {citation['content']}")

    # Chat input
    user_input = st.chat_input("Ask a question...")
    
    if user_input:
        # Display user message
        with st.chat_message("user"):
            st.write(user_input)
        
        # Process message and get response
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    response = st.session_state.conv_manager.process_message(
                        st.session_state.session_id, 
                        user_input
                    )
                    
                    # Display response
                    st.write(response["response"])
                    
                    # Display citations
                    if response["citations"]:
                        with st.expander("Sources"):
                            for i, citation in enumerate(response["citations"], 1):
                                st.markdown(f"**{i}. {citation['source']}**")
                                st.markdown(f"> {citation['content']}")
                except Exception as e:
                    st.error(f"Error processing message: {str(e)}")

# Information section
st.markdown("---")
st.markdown("""
### 📚 About this Chatbot

This RAG-powered chatbot combines:
- **Retrieval**: Finds relevant information from a knowledge base
- **Generation**: Creates natural language responses using AI
- **Citations**: Provides sources for all information
- **Context Management**: Maintains conversation history

### 🚀 Features
- Real-time question answering
- Source attribution for all responses
- Conversation history management
- Knowledge base building from JSON data
""")