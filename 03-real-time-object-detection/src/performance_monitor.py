"""
Performance Monitoring Module for Real-Time Object Detection
"""
import time
import psutil
import GPUtil
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

class PerformanceMonitor:
    def __init__(self):
        """Initialize performance monitor"""
        self.metrics = {
            'timestamps': [],
            'fps': [],
            'cpu_usage': [],
            'memory_usage': [],
            'gpu_usage': [],
            'gpu_memory': []
        }
    
    def start_monitoring(self):
        """Start monitoring performance metrics"""
        print("Performance monitoring started...")
    
    def record_metrics(self, fps):
        """
        Record performance metrics
        
        Parameters:
        fps (float): Frames per second
        """
        timestamp = time.time()
        
        # Record timestamp
        self.metrics['timestamps'].append(timestamp)
        
        # Record FPS
        self.metrics['fps'].append(fps)
        
        # Record CPU usage
        cpu_percent = psutil.cpu_percent(interval=0.1)
        self.metrics['cpu_usage'].append(cpu_percent)
        
        # Record memory usage
        memory = psutil.virtual_memory()
        self.metrics['memory_usage'].append(memory.percent)
        
        # Record GPU usage (if available)
        try:
            gpus = GPUtil.getGPUs()
            if gpus:
                gpu = gpus[0]  # Use first GPU
                self.metrics['gpu_usage'].append(gpu.load * 100)
                self.metrics['gpu_memory'].append(gpu.memoryUtil * 100)
            else:
                self.metrics['gpu_usage'].append(0)
                self.metrics['gpu_memory'].append(0)
        except:
            self.metrics['gpu_usage'].append(0)
            self.metrics['gpu_memory'].append(0)
    
    def get_average_metrics(self):
        """
        Calculate average metrics
        
        Returns:
        dict: Average metrics
        """
        if not self.metrics['fps']:
            return None
        
        return {
            'avg_fps': np.mean(self.metrics['fps']),
            'avg_cpu_usage': np.mean(self.metrics['cpu_usage']),
            'avg_memory_usage': np.mean(self.metrics['memory_usage']),
            'avg_gpu_usage': np.mean(self.metrics['gpu_usage']),
            'avg_gpu_memory': np.mean(self.metrics['gpu_memory'])
        }
    
    def plot_performance(self):
        """Plot performance metrics"""
        if not self.metrics['timestamps']:
            print("No metrics to plot.")
            return
        
        # Convert timestamps to relative time
        timestamps = np.array(self.metrics['timestamps'])
        relative_time = timestamps - timestamps[0]
        
        # Create subplots
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        fig.suptitle('Real-Time Object Detection Performance Metrics')
        
        # Plot FPS
        axes[0, 0].plot(relative_time, self.metrics['fps'], 'b-')
        axes[0, 0].set_title('Frames Per Second (FPS)')
        axes[0, 0].set_xlabel('Time (seconds)')
        axes[0, 0].set_ylabel('FPS')
        axes[0, 0].grid(True)
        
        # Plot CPU usage
        axes[0, 1].plot(relative_time, self.metrics['cpu_usage'], 'r-')
        axes[0, 1].set_title('CPU Usage')
        axes[0, 1].set_xlabel('Time (seconds)')
        axes[0, 1].set_ylabel('CPU Usage (%)')
        axes[0, 1].grid(True)
        
        # Plot Memory usage
        axes[1, 0].plot(relative_time, self.metrics['memory_usage'], 'g-')
        axes[1, 0].set_title('Memory Usage')
        axes[1, 0].set_xlabel('Time (seconds)')
        axes[1, 0].set_ylabel('Memory Usage (%)')
        axes[1, 0].grid(True)
        
        # Plot GPU usage
        axes[1, 1].plot(relative_time, self.metrics['gpu_usage'], 'm-')
        axes[1, 1].set_title('GPU Usage')
        axes[1, 1].set_xlabel('Time (seconds)')
        axes[1, 1].set_ylabel('GPU Usage (%)')
        axes[1, 1].grid(True)
        
        plt.tight_layout()
        plt.show()
    
    def save_metrics(self, filepath):
        """
        Save metrics to CSV file
        
        Parameters:
        filepath (str): Path to save CSV file
        """
        # Convert timestamps to relative time
        if self.metrics['timestamps']:
            timestamps = np.array(self.metrics['timestamps'])
            relative_time = timestamps - timestamps[0]
        else:
            relative_time = []
        
        # Create DataFrame
        df = pd.DataFrame({
            'time_seconds': relative_time,
            'fps': self.metrics['fps'],
            'cpu_usage_percent': self.metrics['cpu_usage'],
            'memory_usage_percent': self.metrics['memory_usage'],
            'gpu_usage_percent': self.metrics['gpu_usage'],
            'gpu_memory_percent': self.metrics['gpu_memory']
        })
        
        # Save to CSV
        df.to_csv(filepath, index=False)
        print(f"Metrics saved to {filepath}")

class InferenceAnalyzer:
    def __init__(self):
        """Initialize inference analyzer"""
        self.inference_times = []
        self.detection_counts = []
    
    def record_inference_time(self, inference_time):
        """
        Record inference time
        
        Parameters:
        inference_time (float): Time taken for inference in seconds
        """
        self.inference_times.append(inference_time)
    
    def record_detection_count(self, count):
        """
        Record number of detections
        
        Parameters:
        count (int): Number of detections
        """
        self.detection_counts.append(count)
    
    def get_inference_statistics(self):
        """
        Get inference time statistics
        
        Returns:
        dict: Inference statistics
        """
        if not self.inference_times:
            return None
        
        return {
            'avg_inference_time': np.mean(self.inference_times),
            'min_inference_time': np.min(self.inference_times),
            'max_inference_time': np.max(self.inference_times),
            'std_inference_time': np.std(self.inference_times),
            'percentile_95': np.percentile(self.inference_times, 95),
            'percentile_99': np.percentile(self.inference_times, 99)
        }
    
    def plot_inference_distribution(self):
        """Plot inference time distribution"""
        if not self.inference_times:
            print("No inference times to plot.")
            return
        
        plt.figure(figsize=(10, 6))
        plt.hist(self.inference_times, bins=50, alpha=0.7, color='blue')
        plt.title('Inference Time Distribution')
        plt.xlabel('Inference Time (seconds)')
        plt.ylabel('Frequency')
        plt.grid(True)
        plt.show()