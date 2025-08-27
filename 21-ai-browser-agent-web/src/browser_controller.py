"""
Browser Controller Module for AI Browser Agent
"""
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.common.keys import Keys
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.chrome.options import Options
from selenium.common.exceptions import TimeoutException, NoSuchElementException
import time
import cv2
import numpy as np
from PIL import Image
import io
import base64
from typing import Dict, Any, List, Tuple

class BrowserController:
    def __init__(self, headless: bool = False, incognito: bool = False):
        """
        Initialize browser controller
        
        Parameters:
        headless (bool): Run browser in headless mode
        incognito (bool): Run browser in incognito mode
        """
        self.headless = headless
        self.incognito = incognito
        self.driver = None
        self.wait_time = 10
        
        # Initialize browser
        self._initialize_browser()
    
    def _initialize_browser(self):
        """Initialize web browser"""
        try:
            chrome_options = Options()
            
            if self.headless:
                chrome_options.add_argument("--headless")
            
            if self.incognito:
                chrome_options.add_argument("--incognito")
            
            # Add other useful options
            chrome_options.add_argument("--no-sandbox")
            chrome_options.add_argument("--disable-dev-shm-usage")
            chrome_options.add_argument("--disable-gpu")
            chrome_options.add_argument("--window-size=1920,1080")
            
            # Initialize driver
            self.driver = webdriver.Chrome(options=chrome_options)
            self.driver.implicitly_wait(self.wait_time)
            
            print("Browser initialized successfully")
            
        except Exception as e:
            print(f"Error initializing browser: {e}")
            self.driver = None
    
    def navigate(self, url: str) -> Dict[str, Any]:
        """
        Navigate to URL
        
        Parameters:
        url (str): URL to navigate to
        
        Returns:
        dict: Navigation result
        """
        if not self.driver:
            return {'success': False, 'error': 'Browser not initialized'}
        
        try:
            # Handle relative URLs
            if not url.startswith(('http://', 'https://')):
                url = 'https://' + url
            
            self.driver.get(url)
            return {'success': True, 'url': url}
        
        except Exception as e:
            return {'success': False, 'error': str(e)}
    
    def click_element(self, target: str) -> Dict[str, Any]:
        """
        Click on element
        
        Parameters:
        target (str): Element to click (text, selector, or description)
        
        Returns:
        dict: Click result
        """
        if not self.driver:
            return {'success': False, 'error': 'Browser not initialized'}
        
        try:
            # Try different strategies to find element
            element = self._find_element(target)
            if element:
                element.click()
                return {'success': True}
            else:
                return {'success': False, 'error': f'Element "{target}" not found'}
        
        except Exception as e:
            return {'success': False, 'error': str(e)}
    
    def fill_field(self, target: str, value: str) -> Dict[str, Any]:
        """
        Fill form field
        
        Parameters:
        target (str): Field to fill
        value (str): Value to fill
        
        Returns:
        dict: Fill result
        """
        if not self.driver:
            return {'success': False, 'error': 'Browser not initialized'}
        
        try:
            # Find element
            element = self._find_element(target)
            if element:
                element.clear()
                element.send_keys(value)
                return {'success': True}
            else:
                return {'success': False, 'error': f'Field "{target}" not found'}
        
        except Exception as e:
            return {'success': False, 'error': str(e)}
    
    def extract_data(self, target: str = None) -> Dict[str, Any]:
        """
        Extract data from page
        
        Parameters:
        target (str): Specific element to extract data from (optional)
        
        Returns:
        dict: Extracted data
        """
        if not self.driver:
            return {'success': False, 'error': 'Browser not initialized'}
        
        try:
            if target:
                # Extract specific element data
                element = self._find_element(target)
                if element:
                    text = element.text
                    return {'success': True, 'extracted_data': {target: text}}
                else:
                    return {'success': False, 'error': f'Element "{target}" not found'}
            else:
                # Extract page title and URL
                title = self.driver.title
                url = self.driver.current_url
                return {
                    'success': True,
                    'extracted_data': {
                        'title': title,
                        'url': url
                    }
                }
        
        except Exception as e:
            return {'success': False, 'error': str(e)}
    
    def scroll_page(self, direction: str = "down") -> Dict[str, Any]:
        """
        Scroll page
        
        Parameters:
        direction (str): Direction to scroll ("up", "down", "top", "bottom")
        
        Returns:
        dict: Scroll result
        """
        if not self.driver:
            return {'success': False, 'error': 'Browser not initialized'}
        
        try:
            if direction == "down":
                self.driver.execute_script("window.scrollBy(0, 500);")
            elif direction == "up":
                self.driver.execute_script("window.scrollBy(0, -500);")
            elif direction == "top":
                self.driver.execute_script("window.scrollTo(0, 0);")
            elif direction == "bottom":
                self.driver.execute_script("window.scrollTo(0, document.body.scrollHeight);")
            
            return {'success': True}
        
        except Exception as e:
            return {'success': False, 'error': str(e)}
    
    def take_screenshot(self) -> Dict[str, Any]:
        """
        Take screenshot of current page
        
        Returns:
        dict: Screenshot result with image data
        """
        if not self.driver:
            return {'success': False, 'error': 'Browser not initialized'}
        
        try:
            # Take screenshot
            screenshot = self.driver.get_screenshot_as_png()
            
            # Convert to numpy array for processing
            nparr = np.frombuffer(screenshot, np.uint8)
            img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            
            return {
                'success': True,
                'screenshot': screenshot,
                'image_array': img,
                'dimensions': img.shape[:2]
            }
        
        except Exception as e:
            return {'success': False, 'error': str(e)}
    
    def _find_element(self, target: str):
        """
        Find element using various strategies
        
        Parameters:
        target (str): Element identifier
        
        Returns:
        WebElement: Found element or None
        """
        if not self.driver:
            return None
        
        # Try exact text match
        try:
            element = self.driver.find_element(By.XPATH, f"//*[text()='{target}']")
            return element
        except:
            pass
        
        # Try partial text match
        try:
            element = self.driver.find_element(By.XPATH, f"//*[contains(text(), '{target}')]")
            return element
        except:
            pass
        
        # Try common selectors
        selectors = [
            (By.ID, target),
            (By.NAME, target),
            (By.CLASS_NAME, target),
            (By.CSS_SELECTOR, f"[aria-label='{target}']"),
            (By.CSS_SELECTOR, f"[placeholder*='{target}']"),
            (By.CSS_SELECTOR, f"[title*='{target}']")
        ]
        
        for by, selector in selectors:
            try:
                element = self.driver.find_element(by, selector)
                return element
            except:
                continue
        
        # Try button-specific selectors
        button_selectors = [
            f"//button[contains(text(), '{target}')]",
            f"//input[@type='button' and @value='{target}']",
            f"//a[contains(text(), '{target}')]"
        ]
        
        for selector in button_selectors:
            try:
                element = self.driver.find_element(By.XPATH, selector)
                return element
            except:
                continue
        
        return None
    
    def wait_for_element(self, target: str, timeout: int = 10) -> bool:
        """
        Wait for element to appear
        
        Parameters:
        target (str): Element to wait for
        timeout (int): Maximum wait time in seconds
        
        Returns:
        bool: True if element appeared, False otherwise
        """
        if not self.driver:
            return False
        
        try:
            # Try different strategies
            selectors = [
                (By.XPATH, f"//*[text()='{target}']"),
                (By.XPATH, f"//*[contains(text(), '{target}')]"),
                (By.ID, target),
                (By.NAME, target),
                (By.CLASS_NAME, target)
            ]
            
            for by, selector in selectors:
                try:
                    WebDriverWait(self.driver, timeout).until(
                        EC.presence_of_element_located((by, selector))
                    )
                    return True
                except TimeoutException:
                    continue
            
            return False
        
        except Exception:
            return False
    
    def close(self):
        """Close browser"""
        if self.driver:
            self.driver.quit()
            self.driver = None

class BrowserSessionManager:
    def __init__(self):
        """Initialize browser session manager"""
        self.sessions = {}
        self.default_session = None
    
    def create_session(self, session_id: str = None, **kwargs) -> str:
        """
        Create new browser session
        
        Parameters:
        session_id (str): Session identifier (optional)
        **kwargs: Browser options
        
        Returns:
        str: Session ID
        """
        if not session_id:
            session_id = f"session_{len(self.sessions) + 1}"
        
        try:
            browser = BrowserController(**kwargs)
            self.sessions[session_id] = browser
            
            if not self.default_session:
                self.default_session = session_id
            
            return session_id
        
        except Exception as e:
            print(f"Error creating session: {e}")
            return None
    
    def get_session(self, session_id: str = None):
        """
        Get browser session
        
        Parameters:
        session_id (str): Session identifier
        
        Returns:
        BrowserController: Browser controller instance
        """
        if not session_id:
            session_id = self.default_session
        
        return self.sessions.get(session_id)
    
    def close_session(self, session_id: str = None):
        """
        Close browser session
        
        Parameters:
        session_id (str): Session identifier
        """
        if not session_id:
            session_id = self.default_session
        
        if session_id in self.sessions:
            browser = self.sessions[session_id]
            browser.close()
            del self.sessions[session_id]
            
            if self.default_session == session_id:
                self.default_session = next(iter(self.sessions), None)

# Example usage
if __name__ == "__main__":
    # Create browser controller
    controller = BrowserController(headless=True)
    
    # Test navigation
    result = controller.navigate("https://www.google.com")
    print(f"Navigation result: {result}")
    
    if result['success']:
        # Take screenshot
        screenshot_result = controller.take_screenshot()
        print(f"Screenshot result: {screenshot_result['success']}")
        
        if screenshot_result['success']:
            print(f"Screenshot dimensions: {screenshot_result['dimensions']}")
    
    # Close browser
    controller.close()
    
    # Test session manager
    session_manager = BrowserSessionManager()
    
    # Create session
    session_id = session_manager.create_session("test_session", headless=True)
    print(f"Created session: {session_id}")
    
    # Get session
    browser = session_manager.get_session(session_id)
    if browser:
        print("Successfully retrieved browser session")
    
    # Close session
    session_manager.close_session(session_id)
    print("Closed session")