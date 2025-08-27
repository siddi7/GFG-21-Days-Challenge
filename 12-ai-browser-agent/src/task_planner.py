"""
Task Planner Module for AI Browser Agent
"""
from typing import List, Dict, Any, Tuple
import time
from dataclasses import dataclass
from enum import Enum

class ActionType(Enum):
    NAVIGATE = "navigate"
    CLICK = "click"
    FILL = "fill"
    EXTRACT = "extract"
    WAIT = "wait"
    SCROLL = "scroll"
    SCREENSHOT = "screenshot"

@dataclass
class Action:
    action_type: ActionType
    target: str = ""
    value: str = ""
    parameters: Dict[str, Any] = None
    dependencies: List[int] = None
    
    def __post_init__(self):
        if self.parameters is None:
            self.parameters = {}
        if self.dependencies is None:
            self.dependencies = []

class TaskPlanner:
    def __init__(self):
        """Initialize task planner"""
        self.action_history = []
    
    def create_plan(self, parsed_command: Dict[str, Any]) -> List[Action]:
        """
        Create action plan from parsed command
        
        Parameters:
        parsed_command (dict): Parsed natural language command
        
        Returns:
        list: List of actions to execute
        """
        action_plan = []
        
        # Convert parsed action plan to Action objects
        parsed_actions = parsed_command.get('action_plan', [])
        
        for i, action_dict in enumerate(parsed_actions):
            action_type = ActionType(action_dict['action'])
            target = action_dict.get('target', '')
            value = action_dict.get('value', '')
            parameters = action_dict.get('parameters', {})
            
            action = Action(
                action_type=action_type,
                target=target,
                value=value,
                parameters=parameters
            )
            
            action_plan.append(action)
        
        # Add implicit actions based on context
        enhanced_plan = self._enhance_plan(action_plan, parsed_command)
        
        return enhanced_plan
    
    def _enhance_plan(self, action_plan: List[Action], 
                     parsed_command: Dict[str, Any]) -> List[Action]:
        """
        Enhance action plan with implicit actions
        
        Parameters:
        action_plan (list): Base action plan
        parsed_command (dict): Parsed command
        
        Returns:
        list: Enhanced action plan
        """
        enhanced_plan = action_plan.copy()
        
        # Add wait actions after navigation
        new_actions = []
        for i, action in enumerate(enhanced_plan):
            new_actions.append(action)
            
            # Add implicit wait after navigation
            if action.action_type == ActionType.NAVIGATE:
                wait_action = Action(
                    action_type=ActionType.WAIT,
                    value="2",  # Wait 2 seconds
                    parameters={'implicit': True}
                )
                new_actions.append(wait_action)
            
            # Add screenshot before data extraction
            elif action.action_type == ActionType.EXTRACT:
                screenshot_action = Action(
                    action_type=ActionType.SCREENSHOT,
                    parameters={'implicit': True}
                )
                new_actions.insert(-1, screenshot_action)  # Insert before extraction
        
        return new_actions
    
    def optimize_plan(self, action_plan: List[Action]) -> List[Action]:
        """
        Optimize action plan for efficiency
        
        Parameters:
        action_plan (list): Action plan to optimize
        
        Returns:
        list: Optimized action plan
        """
        # Remove redundant actions
        optimized = self._remove_redundant_actions(action_plan)
        
        # Group related actions
        optimized = self._group_actions(optimized)
        
        # Add error handling
        optimized = self._add_error_handling(optimized)
        
        return optimized
    
    def _remove_redundant_actions(self, action_plan: List[Action]) -> List[Action]:
        """
        Remove redundant actions from plan
        
        Parameters:
        action_plan (list): Action plan
        
        Returns:
        list: Plan with redundant actions removed
        """
        if len(action_plan) <= 1:
            return action_plan
        
        optimized = [action_plan[0]]
        
        for i in range(1, len(action_plan)):
            current = action_plan[i]
            previous = action_plan[i-1]
            
            # Skip duplicate consecutive clicks on same target
            if (current.action_type == ActionType.CLICK and 
                previous.action_type == ActionType.CLICK and
                current.target == previous.target):
                continue
            
            # Skip consecutive waits
            if (current.action_type == ActionType.WAIT and 
                previous.action_type == ActionType.WAIT):
                # Keep the longer wait
                if float(current.value) < float(previous.value):
                    continue
            
            optimized.append(current)
        
        return optimized
    
    def _group_actions(self, action_plan: List[Action]) -> List[Action]:
        """
        Group related actions for better performance
        
        Parameters:
        action_plan (list): Action plan
        
        Returns:
        list: Plan with grouped actions
        """
        # For now, return as is
        # In a more advanced implementation, this could group
        # actions that can be executed in parallel
        return action_plan
    
    def _add_error_handling(self, action_plan: List[Action]) -> List[Action]:
        """
        Add error handling to action plan
        
        Parameters:
        action_plan (list): Action plan
        
        Returns:
        list: Plan with error handling
        """
        # Add retry mechanisms for critical actions
        enhanced_plan = []
        
        for action in action_plan:
            # Add retry for navigation and form filling
            if action.action_type in [ActionType.NAVIGATE, ActionType.FILL]:
                action.parameters['retry_count'] = action.parameters.get('retry_count', 3)
            
            enhanced_plan.append(action)
        
        return enhanced_plan
    
    def validate_plan(self, action_plan: List[Action]) -> Dict[str, Any]:
        """
        Validate action plan for feasibility
        
        Parameters:
        action_plan (list): Action plan to validate
        
        Returns:
        dict: Validation results
        """
        validation_result = {
            'is_valid': True,
            'errors': [],
            'warnings': [],
            'complexity_score': len(action_plan)
        }
        
        # Check for circular dependencies
        if self._has_circular_dependencies(action_plan):
            validation_result['errors'].append("Circular dependencies detected in action plan")
            validation_result['is_valid'] = False
        
        # Check for missing targets
        for i, action in enumerate(action_plan):
            if not action.target and action.action_type in [ActionType.CLICK, ActionType.FILL]:
                validation_result['warnings'].append(f"Action {i+1} missing target")
        
        # Check plan length
        if len(action_plan) > 20:
            validation_result['warnings'].append("Action plan is very long, may be inefficient")
        
        return validation_result
    
    def _has_circular_dependencies(self, action_plan: List[Action]) -> bool:
        """
        Check for circular dependencies in action plan
        
        Parameters:
        action_plan (list): Action plan
        
        Returns:
        bool: True if circular dependencies exist
        """
        # Simple check - in a real implementation, this would be more sophisticated
        return False

class PlanExecutor:
    def __init__(self):
        """Initialize plan executor"""
        self.execution_history = []
        self.current_step = 0
    
    def execute_plan(self, action_plan: List[Action], browser_controller) -> Dict[str, Any]:
        """
        Execute action plan
        
        Parameters:
        action_plan (list): Action plan to execute
        browser_controller: Browser controller instance
        
        Returns:
        dict: Execution results
        """
        results = {
            'success': True,
            'actions_executed': 0,
            'errors': [],
            'extracted_data': {},
            'execution_time': 0
        }
        
        start_time = time.time()
        
        try:
            for i, action in enumerate(action_plan):
                self.current_step = i
                print(f"Executing step {i+1}/{len(action_plan)}: {action.action_type.value}")
                
                # Execute action
                step_result = self._execute_action(action, browser_controller)
                
                # Record execution
                self.execution_history.append({
                    'step': i,
                    'action': action,
                    'result': step_result,
                    'timestamp': time.time()
                })
                
                results['actions_executed'] += 1
                
                # Handle errors
                if not step_result.get('success', True):
                    error_msg = step_result.get('error', 'Unknown error')
                    results['errors'].append(f"Step {i+1}: {error_msg}")
                    results['success'] = False
                    
                    # Check if we should continue or stop
                    if not step_result.get('continue_on_error', False):
                        break
                
                # Handle extracted data
                if 'extracted_data' in step_result:
                    results['extracted_data'].update(step_result['extracted_data'])
                
                # Handle wait times
                if action.action_type == ActionType.WAIT:
                    wait_time = float(action.value)
                    time.sleep(wait_time)
        
        except Exception as e:
            results['success'] = False
            results['errors'].append(f"Execution error: {str(e)}")
        
        results['execution_time'] = time.time() - start_time
        return results
    
    def _execute_action(self, action: Action, browser_controller) -> Dict[str, Any]:
        """
        Execute a single action
        
        Parameters:
        action (Action): Action to execute
        browser_controller: Browser controller instance
        
        Returns:
        dict: Action execution result
        """
        try:
            if action.action_type == ActionType.NAVIGATE:
                result = browser_controller.navigate(action.target)
            elif action.action_type == ActionType.CLICK:
                result = browser_controller.click_element(action.target)
            elif action.action_type == ActionType.FILL:
                result = browser_controller.fill_field(action.target, action.value)
            elif action.action_type == ActionType.EXTRACT:
                result = browser_controller.extract_data(action.target)
            elif action.action_type == ActionType.WAIT:
                # Wait is handled in the main loop
                result = {'success': True}
            elif action.action_type == ActionType.SCROLL:
                result = browser_controller.scroll_page(action.value)
            elif action.action_type == ActionType.SCREENSHOT:
                result = browser_controller.take_screenshot()
            else:
                result = {
                    'success': False,
                    'error': f"Unknown action type: {action.action_type}"
                }
            
            return result
        
        except Exception as e:
            return {
                'success': False,
                'error': str(e),
                'continue_on_error': False
            }
    
    def get_execution_status(self) -> Dict[str, Any]:
        """
        Get current execution status
        
        Returns:
        dict: Execution status
        """
        return {
            'current_step': self.current_step,
            'total_steps': len(self.execution_history),
            'execution_history': self.execution_history
        }

# Example usage
if __name__ == "__main__":
    # Create task planner
    planner = TaskPlanner()
    executor = PlanExecutor()
    
    # Example parsed command
    parsed_command = {
        'action_plan': [
            {'action': 'navigate', 'target': 'https://www.amazon.com'},
            {'action': 'fill', 'target': 'search box', 'value': 'iPhone 14'},
            {'action': 'click', 'target': 'search button'}
        ]
    }
    
    # Create plan
    action_plan = planner.create_plan(parsed_command)
    print(f"Created action plan with {len(action_plan)} steps:")
    
    for i, action in enumerate(action_plan):
        print(f"  {i+1}. {action.action_type.value} '{action.target}'")
        if action.value:
            print(f"      Value: {action.value}")
        if action.parameters:
            print(f"      Parameters: {action.parameters}")
    
    # Optimize plan
    optimized_plan = planner.optimize_plan(action_plan)
    print(f"\nOptimized plan has {len(optimized_plan)} steps")
    
    # Validate plan
    validation = planner.validate_plan(optimized_plan)
    print(f"\nPlan validation:")
    print(f"  Valid: {validation['is_valid']}")
    print(f"  Complexity: {validation['complexity_score']}")
    if validation['errors']:
        print(f"  Errors: {validation['errors']}")
    if validation['warnings']:
        print(f"  Warnings: {validation['warnings']}")