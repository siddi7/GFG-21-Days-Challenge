"""
Personalization Engine for AI Newsletter Pipeline
"""
from typing import Dict, Any, List
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

class PersonalizationEngine:
    def __init__(self):
        """Initialize personalization engine"""
        pass
    
    async def personalize_content(self, subscriber: Dict[str, Any], 
                                processed_content: Dict[str, Any]) -> Dict[str, Any]:
        """
        Personalize content for a specific subscriber
        
        Parameters:
        subscriber (dict): Subscriber information
        processed_content (dict): Processed content from content processor
        
        Returns:
        dict: Personalized content
        """
        # Extract subscriber information
        subscriber_preferences = subscriber.get("preferences", "").split(",")
        subscriber_preferences = [pref.strip() for pref in subscriber_preferences if pref.strip()]
        
        # Get subscriber engagement history
        engagement_history = subscriber.get("engagement_history", [])
        
        # Personalize featured article
        personalized_featured = self._personalize_featured_article(
            processed_content.get("featured_article"),
            subscriber_preferences,
            engagement_history
        )
        
        # Personalize categorized content
        personalized_categories = self._personalize_categorized_content(
            processed_content.get("categorized_content", {}),
            subscriber_preferences,
            engagement_history
        )
        
        # Personalize recommendations
        personalized_recommendations = self._personalize_recommendations(
            processed_content.get("personalized_recommendations", []),
            subscriber_preferences,
            engagement_history
        )
        
        # Personalize trending content
        personalized_trending = self._personalize_trending_content(
            processed_content.get("trending_article"),
            subscriber_preferences,
            engagement_history
        )
        
        return {
            "subscriber": subscriber,
            "personalized_content": {
                "featured_article": personalized_featured,
                "categorized_content": personalized_categories,
                "personalized_recommendations": personalized_recommendations,
                "trending_article": personalized_trending
            },
            "personalization_metadata": {
                "preferences_used": subscriber_preferences,
                "engagement_history_count": len(engagement_history),
                "personalization_date": datetime.now().isoformat()
            }
        }
    
    def _personalize_featured_article(self, featured_article: Dict[str, Any], 
                                    preferences: List[str], 
                                    engagement_history: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Personalize featured article based on subscriber preferences
        
        Parameters:
        featured_article (dict): Featured article
        preferences (list): Subscriber preferences
        engagement_history (list): Engagement history
        
        Returns:
        dict: Personalized featured article
        """
        # For now, return the featured article as-is
        # In a more advanced implementation, this could be modified based on preferences
        return featured_article
    
    def _personalize_categorized_content(self, categorized_content: Dict[str, List[Dict[str, Any]]], 
                                       preferences: List[str], 
                                       engagement_history: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
        """
        Personalize categorized content based on subscriber preferences
        
        Parameters:
        categorized_content (dict): Categorized content
        preferences (list): Subscriber preferences
        engagement_history (list): Engagement history
        
        Returns:
        dict: Personalized categorized content
        """
        if not preferences:
            return categorized_content
        
        # Filter categories based on preferences
        personalized_content = {}
        
        for category, articles in categorized_content.items():
            # Include category if it matches preferences
            if category.lower() in [pref.lower() for pref in preferences]:
                # Limit articles per category
                personalized_content[category] = articles[:3]
        
        # If no categories match preferences, return all content
        if not personalized_content:
            for category, articles in categorized_content.items():
                personalized_content[category] = articles[:2]  # Fewer articles
        
        return personalized_content
    
    def _personalize_recommendations(self, recommendations: List[Dict[str, Any]], 
                                   preferences: List[str], 
                                   engagement_history: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Personalize recommendations based on preferences and engagement history
        
        Parameters:
        recommendations (list): Recommendations
        preferences (list): Subscriber preferences
        engagement_history (list): Engagement history
        
        Returns:
        list: Personalized recommendations
        """
        if not recommendations:
            return []
        
        # Filter out articles the subscriber has already engaged with
        engaged_urls = set()
        for engagement in engagement_history:
            if engagement.get("type") in ["opened", "clicked"]:
                engaged_urls.add(engagement.get("content_url", ""))
        
        # Filter recommendations
        personalized_recommendations = [
            rec for rec in recommendations 
            if rec.get("url") not in engaged_urls
        ]
        
        # If we don't have enough recommendations, add some back
        if len(personalized_recommendations) < 3:
            # Add unengaged recommendations to reach minimum
            additional_recs = [
                rec for rec in recommendations 
                if rec.get("url") in engaged_urls and len(personalized_recommendations) < 3
            ]
            personalized_recommendations.extend(additional_recs[:3-len(personalized_recommendations)])
        
        return personalized_recommendations[:5]  # Limit to 5 recommendations
    
    def _personalize_trending_content(self, trending_article: Dict[str, Any], 
                                    preferences: List[str], 
                                    engagement_history: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Personalize trending content based on subscriber preferences
        
        Parameters:
        trending_article (dict): Trending article
        preferences (list): Subscriber preferences
        engagement_history (list): Engagement history
        
        Returns:
        dict: Personalized trending content
        """
        # For now, return the trending article as-is
        # In a more advanced implementation, this could be modified based on preferences
        return trending_article
    
    def update_preferences(self, subscriber: Dict[str, Any], 
                          engagement_data: Dict[str, Any]) -> List[str]:
        """
        Update subscriber preferences based on engagement data
        
        Parameters:
        subscriber (dict): Subscriber information
        engagement_data (dict): Engagement data
        
        Returns:
        list: Updated preferences
        """
        current_preferences = subscriber.get("preferences", "").split(",")
        current_preferences = [pref.strip() for pref in current_preferences if pref.strip()]
        
        # Extract content categories from engagement
        content_category = engagement_data.get("content_category", "")
        engagement_type = engagement_data.get("type", "")
        
        # Update preferences based on positive engagement
        if engagement_type in ["opened", "clicked", "shared"]:
            if content_category and content_category not in current_preferences:
                current_preferences.append(content_category)
        
        # Remove preferences based on negative engagement (if implemented)
        # This would require tracking negative signals like unsubscribes
        
        return current_preferences