"""
YOLO Model Implementation for Real-Time Object Detection
"""
import torch
import cv2
import numpy as np
from ultralytics import YOLO
import time

class YOLODetector:
    def __init__(self, model_path='yolov8n.pt', conf_threshold=0.5, iou_threshold=0.4):
        """
        Initialize YOLO detector
        
        Parameters:
        model_path (str): Path to YOLO model file
        conf_threshold (float): Confidence threshold for detections
        iou_threshold (float): IoU threshold for non-max suppression
        """
        self.model_path = model_path
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        
        # Load model
        try:
            self.model = YOLO(model_path)
        except Exception as e:
            print(f"Error loading model: {e}")
            print("Creating a dummy model for demonstration")
            self.model = None
    
    def detect(self, image):
        """
        Perform object detection on an image
        
        Parameters:
        image (numpy array): Input image
        
        Returns:
        list: Detection results
        """
        if self.model is None:
            # Return dummy detections for demonstration
            return self._dummy_detections(image)
        
        # Perform detection
        results = self.model(image, conf=self.conf_threshold, iou=self.iou_threshold)
        
        # Extract detections
        detections = []
        for result in results:
            boxes = result.boxes
            if boxes is not None:
                for box in boxes:
                    detection = {
                        'bbox': box.xyxy[0].cpu().numpy(),  # [x1, y1, x2, y2]
                        'confidence': box.conf[0].cpu().numpy(),
                        'class_id': int(box.cls[0].cpu().numpy()),
                        'class_name': self.model.names[int(box.cls[0])]
                    }
                    detections.append(detection)
        
        return detections
    
    def _dummy_detections(self, image):
        """
        Generate dummy detections for demonstration
        
        Parameters:
        image (numpy array): Input image
        
        Returns:
        list: Dummy detection results
        """
        height, width = image.shape[:2]
        
        # Create some dummy detections
        detections = []
        for i in range(3):
            x1 = np.random.randint(0, width // 2)
            y1 = np.random.randint(0, height // 2)
            x2 = x1 + np.random.randint(50, min(200, width - x1))
            y2 = y1 + np.random.randint(50, min(200, height - y1))
            
            detection = {
                'bbox': np.array([x1, y1, x2, y2]),
                'confidence': np.random.uniform(0.5, 0.95),
                'class_id': np.random.randint(0, 80),
                'class_name': f'object_{i}'
            }
            detections.append(detection)
        
        return detections
    
    def draw_detections(self, image, detections):
        """
        Draw detection results on image
        
        Parameters:
        image (numpy array): Input image
        detections (list): Detection results
        
        Returns:
        numpy array: Image with drawn detections
        """
        image_copy = image.copy()
        
        for detection in detections:
            x1, y1, x2, y2 = detection['bbox'].astype(int)
            confidence = detection['confidence']
            class_name = detection['class_name']
            
            # Draw bounding box
            cv2.rectangle(image_copy, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            # Draw label
            label = f"{class_name}: {confidence:.2f}"
            cv2.putText(image_copy, label, (x1, y1 - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        return image_copy

class RealTimeDetector:
    def __init__(self, model_path='yolov8n.pt', source='camera'):
        """
        Initialize real-time detector
        
        Parameters:
        model_path (str): Path to YOLO model file
        source (str): Source of input ('camera', 'video', or image path)
        """
        self.detector = YOLODetector(model_path)
        self.source = source
        self.fps = 0
    
    def process_camera(self):
        """Process video from camera"""
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("Error: Could not open camera")
            return
        
        prev_time = time.time()
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Perform detection
            detections = self.detector.detect(frame)
            
            # Draw detections
            result_frame = self.detector.draw_detections(frame, detections)
            
            # Calculate FPS
            curr_time = time.time()
            self.fps = 1 / (curr_time - prev_time)
            prev_time = curr_time
            
            # Display FPS
            cv2.putText(result_frame, f"FPS: {self.fps:.2f}", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            
            # Display frame
            cv2.imshow('Real-Time Object Detection', result_frame)
            
            # Break on 'q' key press
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()
    
    def process_video(self, video_path):
        """Process video from file"""
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            print(f"Error: Could not open video {video_path}")
            return
        
        prev_time = time.time()
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Perform detection
            detections = self.detector.detect(frame)
            
            # Draw detections
            result_frame = self.detector.draw_detections(frame, detections)
            
            # Calculate FPS
            curr_time = time.time()
            self.fps = 1 / (curr_time - prev_time)
            prev_time = curr_time
            
            # Display FPS
            cv2.putText(result_frame, f"FPS: {self.fps:.2f}", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            
            # Display frame
            cv2.imshow('Video Object Detection', result_frame)
            
            # Break on 'q' key press
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()
    
    def process_image(self, image_path):
        """Process single image"""
        image = cv2.imread(image_path)
        
        if image is None:
            print(f"Error: Could not load image {image_path}")
            return
        
        # Perform detection
        detections = self.detector.detect(image)
        
        # Draw detections
        result_image = self.detector.draw_detections(image, detections)
        
        # Display image
        cv2.imshow('Image Object Detection', result_image)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        
        return detections
    
    def run(self):
        """Run the detector based on source"""
        if self.source == 'camera':
            self.process_camera()
        elif self.source.endswith(('.mp4', '.avi', '.mov')):
            self.process_video(self.source)
        elif self.source.endswith(('.jpg', '.jpeg', '.png')):
            self.process_image(self.source)
        else:
            print(f"Unsupported source: {self.source}")