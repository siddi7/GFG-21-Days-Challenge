"""Main script for 13-rag-knowledge-chatbot"""

import argparse
import json
import os
from src.knowledge_base import KnowledgeBaseManager, KnowledgeBase
from src.conversation import ConversationManager

def main():
    parser = argparse.ArgumentParser(description="RAG-powered Knowledge Base Chatbot")
    parser.add_argument("--mode", choices=["build_kb", "chat", "interactive"], 
                       default="interactive", help="Operation mode")
    parser.add_argument("--data_path", type=str, help="Path to knowledge base data file")
    parser.add_argument("--kb_path", type=str, default="chroma_db", help="Path to knowledge base")
    
    args = parser.parse_args()
    
    if args.mode == "build_kb":
        if not args.data_path:
            print("Error: --data_path is required for build_kb mode")
            return
        
        print("Building knowledge base...")
        kb_manager = KnowledgeBaseManager(args.kb_path)
        kb_manager.build_knowledge_base(args.data_path)
        print("Knowledge base built successfully!")
        
    elif args.mode == "chat":
        print("Starting chat mode...")
        kb = KnowledgeBase(args.kb_path)
        conv_manager = ConversationManager(kb)
        session_id = conv_manager.create_session()
        
        print("Chatbot: Hello! I'm your RAG-powered knowledge base assistant. Ask me anything!")
        print("Type 'quit' to exit, 'clear' to clear history, or 'stats' for statistics.")
        
        while True:
            user_input = input("\nYou: ").strip()
            
            if user_input.lower() == 'quit':
                print("Chatbot: Goodbye!")
                break
            elif user_input.lower() == 'clear':
                conv_manager.clear_history(session_id)
                print("Chatbot: History cleared.")
                continue
            elif user_input.lower() == 'stats':
                stats = kb.get_document_count()
                print(f"Chatbot: Knowledge base contains {stats} documents.")
                continue
            elif not user_input:
                continue
            
            # Process message
            response = conv_manager.process_message(session_id, user_input)
            
            print(f"\nChatbot: {response['response']}")
            
            # Show citations
            if response['citations']:
                print("\nSources:")
                for i, citation in enumerate(response['citations'], 1):
                    print(f"  {i}. {citation['source']}: {citation['content'][:100]}...")
    
    else:  # interactive mode
        print("Starting interactive mode...")
        print("Choose an option:")
        print("1. Build knowledge base")
        print("2. Start chat")
        print("3. Exit")
        
        choice = input("Enter choice (1-3): ").strip()
        
        if choice == "1":
            data_path = input("Enter path to knowledge base data file: ").strip()
            if not data_path:
                print("Error: Data path is required")
                return
            
            kb_manager = KnowledgeBaseManager("chroma_db")
            kb_manager.build_knowledge_base(data_path)
            print("Knowledge base built successfully!")
            
        elif choice == "2":
            kb = KnowledgeBase("chroma_db")
            conv_manager = ConversationManager(kb)
            session_id = conv_manager.create_session()
            
            print("\nChatbot: Hello! I'm your RAG-powered knowledge base assistant. Ask me anything!")
            print("Type 'quit' to exit, 'clear' to clear history, or 'stats' for statistics.")
            
            while True:
                user_input = input("\nYou: ").strip()
                
                if user_input.lower() == 'quit':
                    print("Chatbot: Goodbye!")
                    break
                elif user_input.lower() == 'clear':
                    conv_manager.clear_history(session_id)
                    print("Chatbot: History cleared.")
                    continue
                elif user_input.lower() == 'stats':
                    stats = kb.get_document_count()
                    print(f"Chatbot: Knowledge base contains {stats} documents.")
                    continue
                elif not user_input:
                    continue
                
                # Process message
                response = conv_manager.process_message(session_id, user_input)
                
                print(f"\nChatbot: {response['response']}")
                
                # Show citations
                if response['citations']:
                    print("\nSources:")
                    for i, citation in enumerate(response['citations'], 1):
                        print(f"  {i}. {citation['source']}: {citation['content'][:100]}...")
        
        else:
            print("Exiting...")

if __name__ == "__main__":
    main()