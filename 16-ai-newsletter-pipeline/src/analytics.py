"""
Analytics Module for AI Newsletter Pipeline
"""
from typing import Dict, Any, List
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import json
import os

class AnalyticsEngine:
    def __init__(self):
        """Initialize analytics engine"""
        self.metrics = {}
    
    async def track_distribution(self, distribution_results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Track distribution metrics
        
        Parameters:
        distribution_results (list): Results from content distribution
        
        Returns:
        dict: Distribution metrics
        """
        total_sent = len(distribution_results)
        successful_sends = sum(1 for result in distribution_results if result.get("success", False))
        failed_sends = total_sent - successful_sends
        
        success_rate = successful_sends / total_sent if total_sent > 0 else 0
        
        metrics = {
            "total_sent": total_sent,
            "successful_sends": successful_sends,
            "failed_sends": failed_sends,
            "success_rate": round(success_rate, 4),
            "timestamp": datetime.now().isoformat()
        }
        
        self.metrics["distribution"] = metrics
        return metrics
    
    async def track_engagement(self, engagement_data: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Track engagement metrics
        
        Parameters:
        engagement_data (list): Engagement data from subscribers
        
        Returns:
        dict: Engagement metrics
        """
        if not engagement_data:
            return {"message": "No engagement data available"}
        
        # Convert to DataFrame for easier analysis
        df = pd.DataFrame(engagement_data)
        
        # Basic engagement metrics
        total_engagements = len(df)
        unique_subscribers = df['subscriber_id'].nunique() if 'subscriber_id' in df.columns else 0
        
        # Engagement by type
        engagement_by_type = df['type'].value_counts().to_dict() if 'type' in df.columns else {}
        
        # Engagement rate
        engagement_rate = unique_subscribers / 1000 if unique_subscribers > 0 else 0  # Assuming 1000 subscribers
        
        # Click-through rate (if URL data available)
        clicks = len(df[df['type'] == 'clicked']) if 'type' in df.columns else 0
        ctr = clicks / total_engagements if total_engagements > 0 else 0
        
        metrics = {
            "total_engagements": total_engagements,
            "unique_subscribers_engaged": unique_subscribers,
            "engagement_rate": round(engagement_rate, 4),
            "click_through_rate": round(ctr, 4),
            "engagement_by_type": engagement_by_type,
            "timestamp": datetime.now().isoformat()
        }
        
        self.metrics["engagement"] = metrics
        return metrics
    
    async def analyze_content_performance(self, content_data: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Analyze content performance metrics
        
        Parameters:
        content_data (list): Content performance data
        
        Returns:
        dict: Content performance metrics
        """
        if not content_data:
            return {"message": "No content performance data available"}
        
        # Convert to DataFrame
        df = pd.DataFrame(content_data)
        
        # Performance metrics
        total_articles = len(df)
        
        # Average engagement (if engagement data available)
        avg_engagement = df['engagement_score'].mean() if 'engagement_score' in df.columns else 0
        
        # Top performing content
        top_content = df.nlargest(5, 'engagement_score') if 'engagement_score' in df.columns else df.head(5)
        
        # Performance by category
        category_performance = {}
        if 'category' in df.columns and 'engagement_score' in df.columns:
            category_performance = df.groupby('category')['engagement_score'].mean().to_dict()
        
        metrics = {
            "total_articles": total_articles,
            "average_engagement_score": round(avg_engagement, 4),
            "top_performing_content": top_content[['title', 'engagement_score']].to_dict('records') if 'title' in top_content.columns else [],
            "category_performance": category_performance,
            "timestamp": datetime.now().isoformat()
        }
        
        self.metrics["content_performance"] = metrics
        return metrics
    
    async def generate_insights(self) -> Dict[str, Any]:
        """
        Generate insights from collected metrics
        
        Returns:
        dict: Generated insights
        """
        insights = []
        
        # Distribution insights
        if "distribution" in self.metrics:
            dist_metrics = self.metrics["distribution"]
            if dist_metrics["success_rate"] < 0.95:
                insights.append("Distribution success rate is below 95%. Check email delivery issues.")
            else:
                insights.append("Distribution is performing well with high success rate.")
        
        # Engagement insights
        if "engagement" in self.metrics:
            eng_metrics = self.metrics["engagement"]
            if eng_metrics["engagement_rate"] < 0.2:
                insights.append("Engagement rate is low. Consider improving content relevance.")
            elif eng_metrics["engagement_rate"] > 0.5:
                insights.append("High engagement rate indicates strong content relevance.")
            
            # CTR insights
            if eng_metrics.get("click_through_rate", 0) < 0.1:
                insights.append("Click-through rate is low. Review call-to-action effectiveness.")
        
        # Content performance insights
        if "content_performance" in self.metrics:
            perf_metrics = self.metrics["content_performance"]
            if perf_metrics["average_engagement_score"] < 0.5:
                insights.append("Overall content engagement is low. Review content quality.")
            
            # Category insights
            category_perf = perf_metrics.get("category_performance", {})
            if category_perf:
                best_category = max(category_perf, key=category_perf.get)
                worst_category = min(category_perf, key=category_perf.get)
                insights.append(f"Best performing category: {best_category}")
                insights.append(f"Lowest performing category: {worst_category}")
        
        return {
            "insights": insights,
            "generated_at": datetime.now().isoformat()
        }
    
    def save_metrics(self, filepath: str = None) -> str:
        """
        Save metrics to file
        
        Parameters:
        filepath (str): File path to save metrics
        
        Returns:
        str: Path to saved metrics file
        """
        if not filepath:
            # Create analytics directory if it doesn't exist
            analytics_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "analytics")
            os.makedirs(analytics_dir, exist_ok=True)
            filepath = os.path.join(analytics_dir, f"metrics_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
        
        with open(filepath, 'w') as f:
            json.dump(self.metrics, f, indent=2, default=str)
        
        return filepath
    
    def load_metrics(self, filepath: str) -> Dict[str, Any]:
        """
        Load metrics from file
        
        Parameters:
        filepath (str): File path to load metrics from
        
        Returns:
        dict: Loaded metrics
        """
        try:
            with open(filepath, 'r') as f:
                self.metrics = json.load(f)
            return self.metrics
        except Exception as e:
            print(f"Error loading metrics: {e}")
            return {}
    
    async def generate_report(self) -> Dict[str, Any]:
        """
        Generate comprehensive analytics report
        
        Returns:
        dict: Analytics report
        """
        report = {
            "report_title": "AI Newsletter Pipeline Analytics Report",
            "generated_at": datetime.now().isoformat(),
            "metrics": self.metrics,
            "insights": await self.generate_insights()
        }
        
        return report