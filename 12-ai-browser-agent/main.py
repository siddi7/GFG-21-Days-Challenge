"""Main script for 12-ai-browser-agent"""
import argparse
import os
import sys
import json
import time
from typing import List, Dict, Any

# Add src directory to Python path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

# Import custom modules
from src.nlp_processor import NLPProcessor, CommandExpander, CommandValidator
from src.task_planner import TaskPlanner, PlanExecutor
from src.browser_controller import BrowserController, BrowserSessionManager
from src.element_detector import ElementDetector

def execute_task(command: str, headless: bool = True, incognito: bool = False) -> Dict[str, Any]:
    """
    Execute browser automation task
    
    Parameters:
    command (str): Natural language command
    headless (bool): Run browser in headless mode
    incognito (bool): Run browser in incognito mode
    
    Returns:
    dict: Task execution results
    """
    print(f"Executing task: {command}")
    
    # Initialize components
    nlp_processor = NLPProcessor()
    command_expander = CommandExpander()
    command_validator = CommandValidator()
    task_planner = TaskPlanner()
    browser_manager = BrowserSessionManager()
    
    try:
        # Parse command
        print("Parsing command...")
        parsed_command = nlp_processor.parse_command(command)
        
        # Validate command
        print("Validating command...")
        validation_result = command_validator.validate_command(parsed_command)
        
        if not validation_result['is_valid']:
            return {
                'success': False,
                'error': 'Command validation failed',
                'validation_details': validation_result
            }
        
        # Create action plan
        print("Creating action plan...")
        action_plan = task_planner.create_plan(parsed_command)
        
        # Optimize plan
        print("Optimizing action plan...")
        optimized_plan = task_planner.optimize_plan(action_plan)
        
        # Validate plan
        print("Validating action plan...")
        plan_validation = task_planner.validate_plan(optimized_plan)
        
        if not plan_validation['is_valid']:
            return {
                'success': False,
                'error': 'Action plan validation failed',
                'plan_validation': plan_validation
            }
        
        # Create browser session
        print("Creating browser session...")
        session_id = browser_manager.create_session(
            headless=headless,
            incognito=incognito
        )
        
        if not session_id:
            return {
                'success': False,
                'error': 'Failed to create browser session'
            }
        
        browser = browser_manager.get_session(session_id)
        
        # Execute plan
        print("Executing action plan...")
        plan_executor = PlanExecutor()
        execution_result = plan_executor.execute_plan(optimized_plan, browser)
        
        # Close browser session
        browser_manager.close_session(session_id)
        
        # Prepare results
        results = {
            'success': execution_result['success'],
            'command': command,
            'parsed_command': parsed_command,
            'action_plan': [action.__dict__ for action in optimized_plan],
            'execution_result': execution_result,
            'validation': validation_result,
            'plan_validation': plan_validation
        }
        
        return results
        
    except Exception as e:
        # Ensure browser is closed even if error occurs
        try:
            browser_manager.close_session(session_id)
        except:
            pass
        
        return {
            'success': False,
            'error': str(e)
        }

def interactive_mode():
    """Run in interactive mode"""
    print("AI Browser Agent - Interactive Mode")
    print("Type 'quit' to exit, 'help' for available commands")
    
    # Initialize components
    browser_manager = BrowserSessionManager()
    session_id = None
    
    while True:
        try:
            command = input("\n> ").strip()
            
            if command.lower() == 'quit':
                break
            elif command.lower() == 'help':
                print("Available commands:")
                print("  - Natural language commands (e.g., 'Search for iPhone 14 on Amazon')")
                print("  - 'quit' - Exit interactive mode")
                print("  - 'help' - Show this help")
                print("  - 'status' - Show browser status")
                print("  - 'close' - Close current browser session")
                continue
            elif command.lower() == 'status':
                status = "No active session" if not session_id else f"Active session: {session_id}"
                print(f"Browser status: {status}")
                continue
            elif command.lower() == 'close':
                if session_id:
                    browser_manager.close_session(session_id)
                    session_id = None
                    print("Browser session closed")
                else:
                    print("No active session")
                continue
            elif not command:
                continue
            
            # Execute command
            start_time = time.time()
            results = execute_task(command, headless=False)  # Non-headless for interactive mode
            execution_time = time.time() - start_time
            
            # Display results
            if results['success']:
                print(f"✅ Task completed successfully in {execution_time:.2f} seconds")
                
                # Show extracted data if any
                extracted_data = results['execution_result'].get('extracted_data', {})
                if extracted_data:
                    print("\n📊 Extracted Data:")
                    for key, value in extracted_data.items():
                        print(f"  {key}: {value}")
                
                # Show execution summary
                actions_executed = results['execution_result']['actions_executed']
                print(f"\n📈 Execution Summary:")
                print(f"  Actions executed: {actions_executed}")
                print(f"  Execution time: {execution_time:.2f}s")
                
            else:
                print(f"❌ Task failed: {results['error']}")
                
                # Show details if available
                if 'validation_details' in results:
                    validation = results['validation_details']
                    if validation['errors']:
                        print("Validation errors:")
                        for error in validation['errors']:
                            print(f"  - {error}")
                
                if 'plan_validation' in results:
                    plan_validation = results['plan_validation']
                    if plan_validation['errors']:
                        print("Plan validation errors:")
                        for error in plan_validation['errors']:
                            print(f"  - {error}")
        
        except KeyboardInterrupt:
            print("\nInterrupted by user")
            break
        except Exception as e:
            print(f"Error: {e}")

def main():
    print("Starting 12-ai-browser-agent: AI Browser Agent for Web Automation...")
    
    # Set up argument parser
    parser = argparse.ArgumentParser(description="AI Browser Agent for Web Automation")
    parser.addargument("--task", type=str, help="Natural language task to execute")
    parser.add_argument("--interactive", action="store_true", help="Run in interactive mode")
    parser.add_argument("--headless", action="store_true", help="Run browser in headless mode")
    parser.add_argument("--incognito", action="store_true", help="Run browser in incognito mode")
    parser.add_argument("--output", type=str, help="Output file for results")
    
    args = parser.parse_args()
    
    if args.interactive:
        # Interactive mode
        interactive_mode()
    
    elif args.task:
        # Execute single task
        try:
            results = execute_task(
                args.task, 
                headless=args.headless,
                incognito=args.incognito
            )
            
            # Display results
            if results['success']:
                print("✅ Task completed successfully!")
                
                # Show extracted data if any
                extracted_data = results['execution_result'].get('extracted_data', {})
                if extracted_data:
                    print("\n📊 Extracted Data:")
                    for key, value in extracted_data.items():
                        print(f"  {key}: {value}")
                
                # Show execution summary
                actions_executed = results['execution_result']['actions_executed']
                execution_time = results['execution_result']['execution_time']
                print(f"\n📈 Execution Summary:")
                print(f"  Actions executed: {actions_executed}")
                print(f"  Execution time: {execution_time:.2f}s")
            else:
                print(f"❌ Task failed: {results['error']}")
            
            # Save results if output file specified
            if args.output:
                with open(args.output, 'w') as f:
                    json.dump(results, f, indent=2)
                print(f"Results saved to {args.output}")
        
        except Exception as e:
            print(f"Error executing task: {e}")
    
    else:
        # Demonstration mode
        print("Running demonstration...")
        print("Example usage:")
        print("  python main.py --task \"Search for iPhone 14 on Amazon\"")
        print("  python main.py --interactive")
        print("  python main.py --task \"Find the weather in New York\" --headless")

if __name__ == "__main__":
    main()