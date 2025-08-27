"""
Content Processor for AI Newsletter Pipeline
"""
from typing import Dict, Any, List
import numpy as np
from datetime import datetime
import re

class ContentProcessor:
    def __init__(self):
        """Initialize content processor"""
        pass
    
    async def process_content(self, articles: List[Dict[str, Any]], 
                            subscriber_preferences: List[str] = None) -> Dict[str, Any]:
        """
        Process and categorize content
        
        Parameters:
        articles (list): List of articles to process
        subscriber_preferences (list): Subscriber preferences for personalization
        
        Returns:
        dict: Processed content organized by category
        """
        # Categorize articles
        categorized_content = self._categorize_articles(articles)
        
        # Extract featured article
        featured_article = self._extract_featured_article(articles)
        
        # Generate personalized recommendations
        personalized_recommendations = self._generate_recommendations(
            articles, subscriber_preferences
        )
        
        # Identify trending content
        trending_article = self._identify_trending(articles)
        
        return {
            "categorized_content": categorized_content,
            "featured_article": featured_article,
            "personalized_recommendations": personalized_recommendations,
            "trending_article": trending_article,
            "processing_metadata": {
                "total_articles": len(articles),
                "categories": list(categorized_content.keys()),
                "processing_date": datetime.now().isoformat()
            }
        }
    
    def _categorize_articles(self, articles: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
        """
        Categorize articles by their category
        
        Parameters:
        articles (list): List of articles
        
        Returns:
        dict: Articles organized by category
        """
        categorized = {}
        
        for article in articles:
            category = article.get("category", "general")
            
            if category not in categorized:
                categorized[category] = []
            
            categorized[category].append(article)
        
        return categorized
    
    def _extract_featured_article(self, articles: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Extract featured article based on relevance and quality
        
        Parameters:
        articles (list): List of articles
        
        Returns:
        dict: Featured article
        """
        if not articles:
            return None
        
        # Simple algorithm: select article with longest summary (assumed to be more detailed)
        featured = max(articles, key=lambda x: len(x.get("summary", "")))
        return featured
    
    def _generate_recommendations(self, articles: List[Dict[str, Any]], 
                                preferences: List[str] = None) -> List[Dict[str, Any]]:
        """
        Generate personalized recommendations based on preferences
        
        Parameters:
        articles (list): List of articles
        preferences (list): Subscriber preferences
        
        Returns:
        list: Personalized recommendations
        """
        if not preferences or not articles:
            # Return random articles if no preferences
            return articles[:3] if articles else []
        
        # Score articles based on preference matching
        scored_articles = []
        for article in articles:
            score = self._calculate_relevance_score(article, preferences)
            scored_articles.append((score, article))
        
        # Sort by score and return top recommendations
        scored_articles.sort(key=lambda x: x[0], reverse=True)
        recommendations = [article for score, article in scored_articles[:5]]
        
        return recommendations
    
    def _calculate_relevance_score(self, article: Dict[str, Any], 
                                 preferences: List[str]) -> float:
        """
        Calculate relevance score for an article based on preferences
        
        Parameters:
        article (dict): Article to score
        preferences (list): Subscriber preferences
        
        Returns:
        float: Relevance score
        """
        score = 0.0
        
        # Check category match
        category = article.get("category", "").lower()
        if category in [pref.lower() for pref in preferences]:
            score += 1.0
        
        # Check title and summary for preference keywords
        title = article.get("title", "").lower()
        summary = article.get("summary", "").lower()
        content = title + " " + summary
        
        for preference in preferences:
            preference_lower = preference.lower()
            if preference_lower in content:
                score += 0.5
        
        return score
    
    def _identify_trending(self, articles: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Identify trending article based on recency and potential
        
        Parameters:
        articles (list): List of articles
        
        Returns:
        dict: Trending article
        """
        if not articles:
            return None
        
        # Simple approach: most recent article
        # In a real implementation, this would consider engagement metrics
        try:
            # Sort by publication date
            sorted_articles = sorted(
                articles, 
                key=lambda x: x.get("published", ""), 
                reverse=True
            )
            return sorted_articles[0] if sorted_articles else None
        except:
            # Fallback to first article if sorting fails
            return articles[0] if articles else None