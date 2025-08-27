"""
Web Element Detector Module for AI Browser Agent
"""
import cv2
import numpy as np
from PIL import Image
import pytesseract
from typing import List, Dict, Any, Tuple
import re

class ElementDetector:
    def __init__(self):
        """Initialize element detector"""
        pass
    
    def detect_elements(self, screenshot: np.ndarray) -> List[Dict[str, Any]]:
        """
        Detect UI elements in webpage screenshot
        
        Parameters:
        screenshot (np.ndarray): Webpage screenshot
        
        Returns:
        list: List of detected elements with bounding boxes and types
        """
        # Convert to grayscale
        gray = cv2.cvtColor(screenshot, cv2.COLOR_BGR2GRAY)
        
        # Apply threshold to get binary image
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
        # Find contours
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Filter and classify contours
        elements = []
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            
            # Filter based on size
            if w > 10 and h > 10 and w < screenshot.shape[1] and h < screenshot.shape[0]:
                # Classify element type
                element_type = self._classify_element(screenshot[y:y+h, x:x+w], w, h)
                
                # Extract text if it's a text-containing element
                text = ""
                if element_type in ['button', 'input', 'link', 'label']:
                    text = self._extract_text(screenshot[y:y+h, x:x+w])
                
                elements.append({
                    'type': element_type,
                    'bbox': (x, y, w, h),
                    'text': text,
                    'confidence': self._calculate_confidence(contour, w, h)
                })
        
        return elements
    
    def _classify_element(self, roi: np.ndarray, width: int, height: int) -> str:
        """
        Classify element type based on visual features
        
        Parameters:
        roi (np.ndarray): Region of interest
        width (int): Element width
        height (int): Element height
        
        Returns:
        str: Element type
        """
        # Aspect ratio analysis
        aspect_ratio = width / height if height > 0 else 0
        
        # Color analysis
        if len(roi.shape) == 3:
            # Check for uniform color (likely a button or input field)
            hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
            hue_std = np.std(hsv[:, :, 0])
            saturation_std = np.std(hsv[:, :, 1])
            value_std = np.std(hsv[:, :, 2])
            
            # If color is relatively uniform, likely a button or input
            if hue_std < 20 and saturation_std < 50:
                if aspect_ratio > 2:  # Wide element
                    return 'input'
                else:
                    return 'button'
        
        # Size-based classification
        if width > 100 and height > 30:
            return 'button'  # Large element, likely a button
        elif width > 200 and height > 20:
            return 'input'   # Wide and short, likely an input field
        elif width < 30 and height < 30:
            return 'icon'    # Small element, likely an icon
        elif aspect_ratio > 3:
            return 'link'    # Long and thin, likely a link
        else:
            return 'unknown'
    
    def _extract_text(self, roi: np.ndarray) -> str:
        """
        Extract text from region of interest
        
        Parameters:
        roi (np.ndarray): Region of interest
        
        Returns:
        str: Extracted text
        """
        try:
            # Preprocess for better OCR
            gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) if len(roi.shape) == 3 else roi
            
            # Apply threshold
            _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            
            # Extract text
            text = pytesseract.image_to_string(thresh, config='--psm 7')
            return text.strip()
        except:
            return ""
    
    def _calculate_confidence(self, contour: np.ndarray, width: int, height: int) -> float:
        """
        Calculate confidence score for element detection
        
        Parameters:
        contour (np.ndarray): Contour points
        width (int): Element width
        height (int): Element height
        
        Returns:
        float: Confidence score (0.0 to 1.0)
        """
        # Base confidence on contour properties
        area = cv2.contourArea(contour)
        perimeter = cv2.arcLength(contour, True)
        
        # Simple confidence calculation
        if perimeter > 0:
            compactness = (4 * np.pi * area) / (perimeter * perimeter)
            # Higher compactness (closer to 1) indicates more circular/regular shape
            confidence = min(1.0, compactness * 2)
        else:
            confidence = 0.5
        
        # Adjust based on size
        size_factor = min(1.0, (width * height) / 10000)
        confidence = confidence * size_factor
        
        return max(0.0, min(1.0, confidence))

class ElementMatcher:
    def __init__(self):
        """Initialize element matcher"""
        pass
    
    def match_element(self, target_description: str, elements: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Match element based on natural language description
        
        Parameters:
        target_description (str): Description of target element
        elements (list): List of detected elements
        
        Returns:
        dict: Best matching element
        """
        if not elements:
            return None
        
        # Simple keyword matching approach
        target_description = target_description.lower()
        
        # Score each element
        scored_elements = []
        for element in elements:
            score = 0.0
            
            # Text matching
            if element['text']:
                element_text = element['text'].lower()
                if target_description in element_text:
                    score += 0.5
                elif any(word in element_text for word in target_description.split()):
                    score += 0.3
            
            # Type matching
            element_type = element['type']
            if element_type in target_description:
                score += 0.2
            
            # Position preference (elements near top-left are often primary)
            x, y, w, h = element['bbox']
            position_score = 1.0 - (x + y) / 1000  # Normalize by assuming 1000px max
            score += position_score * 0.1
            
            scored_elements.append((element, score))
        
        # Sort by score
        scored_elements.sort(key=lambda x: x[1], reverse=True)
        
        # Return best match if confidence is high enough
        if scored_elements and scored_elements[0][1] > 0.3:
            return scored_elements[0][0]
        else:
            return None
    
    def find_elements_by_type(self, element_type: str, elements: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Find all elements of a specific type
        
        Parameters:
        element_type (str): Element type to find
        elements (list): List of detected elements
        
        Returns:
        list: Matching elements
        """
        return [elem for elem in elements if elem['type'] == element_type]

class VisualAnalyzer:
    def __init__(self):
        """Initialize visual analyzer"""
        pass
    
    def analyze_page_structure(self, screenshot: np.ndarray) -> Dict[str, Any]:
        """
        Analyze overall page structure
        
        Parameters:
        screenshot (np.ndarray): Webpage screenshot
        
        Returns:
        dict: Page structure analysis
        """
        height, width = screenshot.shape[:2]
        
        # Detect main content area (simplified approach)
        gray = cv2.cvtColor(screenshot, cv2.COLOR_BGR2GRAY)
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
        # Find content contours
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Find largest content area
        largest_area = 0
        main_content_bbox = (0, 0, width, height)
        
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            area = w * h
            if area > largest_area and w > width * 0.5 and h > height * 0.3:
                largest_area = area
                main_content_bbox = (x, y, w, h)
        
        return {
            'dimensions': (width, height),
            'main_content_area': main_content_bbox,
            'content_density': len(contours) / (width * height),
            'dominant_colors': self._extract_dominant_colors(screenshot)
        }
    
    def _extract_dominant_colors(self, image: np.ndarray, k: int = 3) -> List[Tuple[int, int, int]]:
        """
        Extract dominant colors from image
        
        Parameters:
        image (np.ndarray): Input image
        k (int): Number of dominant colors to extract
        
        Returns:
        list: Dominant colors as RGB tuples
        """
        # Reshape image to be a list of pixels
        pixels = image.reshape((-1, 3))
        
        # Convert to float
        pixels = np.float32(pixels)
        
        # Define criteria and apply k-means
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
        _, labels, centers = cv2.kmeans(pixels, k, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)
        
        # Convert back to 8-bit values
        centers = np.uint8(centers)
        
        # Return dominant colors
        return [tuple(map(int, color)) for color in centers]

# Example usage
if __name__ == "__main__":
    # Create element detector
    detector = ElementDetector()
    matcher = ElementMatcher()
    analyzer = VisualAnalyzer()
    
    # Create a sample screenshot (in practice, you'd load an actual screenshot)
    sample_screenshot = np.ones((600, 800, 3), dtype=np.uint8) * 255
    
    # Add some sample elements (for demonstration)
    cv2.rectangle(sample_screenshot, (100, 100), (300, 150), (0, 0, 255), -1)  # Red button
    cv2.rectangle(sample_screenshot, (100, 200), (500, 240), (255, 255, 0), -1)  # Yellow input
    
    # Detect elements
    elements = detector.detect_elements(sample_screenshot)
    print(f"Detected {len(elements)} elements")
    
    for i, element in enumerate(elements):
        print(f"  Element {i+1}: {element['type']} at {element['bbox']}")
        if element['text']:
            print(f"    Text: {element['text']}")
        print(f"    Confidence: {element['confidence']:.3f}")
    
    # Match element
    target_element = matcher.match_element("search button", elements)
    if target_element:
        print(f"\nBest match for 'search button': {target_element['type']} at {target_element['bbox']}")
    else:
        print("\nNo good match found for 'search button'")
    
    # Analyze page structure
    structure = analyzer.analyze_page_structure(sample_screenshot)
    print(f"\nPage structure analysis:")
    print(f"  Dimensions: {structure['dimensions']}")
    print(f"  Main content area: {structure['main_content_area']}")
    print(f"  Content density: {structure['content_density']:.3f}")
    print(f"  Dominant colors: {structure['dominant_colors']}")