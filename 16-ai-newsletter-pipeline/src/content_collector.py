"""
Content Collector for AI Newsletter Pipeline
"""
from typing import Dict, Any, List
import feedparser
import requests
from bs4 import BeautifulSoup
import json
import os
from datetime import datetime, timedelta

class ContentCollector:
    def __init__(self):
        """Initialize content collector"""
        # Sample RSS feeds for different categories
        self.rss_feeds = {
            "technology": [
                "https://feeds.feedburner.com/oreilly/radar",
                "https://techcrunch.com/feed/"
            ],
            "ai": [
                "https://www.artificialintelligence-news.com/feed/",
                "https://ai.googleblog.com/feeds/posts/default"
            ],
            "data_science": [
                "https://datascienceweekly.org/issues.atom",
                "https://www.kdnuggets.com/feed"
            ],
            "python": [
                "https://planetpython.org/rss20.xml",
                "https://feeds.feedburner.com/PythonSoftwareFoundationNews"
            ]
        }
    
    async def collect_content(self, categories: List[str] = None, 
                            max_articles: int = 50) -> List[Dict[str, Any]]:
        """
        Collect content from various sources
        
        Parameters:
        categories (list): List of categories to collect content for
        max_articles (int): Maximum number of articles to collect
        
        Returns:
        list: Collected articles
        """
        articles = []
        
        # If no categories specified, use all
        if not categories:
            categories = list(self.rss_feeds.keys())
        
        # Collect from RSS feeds
        for category in categories:
            if category in self.rss_feeds:
                for feed_url in self.rss_feeds[category]:
                    try:
                        feed_articles = self._collect_from_rss(feed_url, category)
                        articles.extend(feed_articles)
                    except Exception as e:
                        print(f"Error collecting from {feed_url}: {e}")
        
        # Limit articles
        articles = articles[:max_articles]
        
        # Add sample data if no real articles collected
        if not articles:
            articles = self._generate_sample_articles(categories)
        
        return articles
    
    def _collect_from_rss(self, feed_url: str, category: str) -> List[Dict[str, Any]]:
        """
        Collect articles from RSS feed
        
        Parameters:
        feed_url (str): RSS feed URL
        category (str): Category for articles
        
        Returns:
        list: Articles from RSS feed
        """
        try:
            # Parse RSS feed
            feed = feedparser.parse(feed_url)
            
            articles = []
            for entry in feed.entries[:5]:  # Limit to 5 articles per feed
                article = {
                    "title": entry.get("title", "Untitled"),
                    "url": entry.get("link", ""),
                    "summary": self._clean_summary(entry.get("summary", "")),
                    "published": entry.get("published", ""),
                    "category": category,
                    "source": feed.get("feed", {}).get("title", "Unknown Source")
                }
                articles.append(article)
            
            return articles
        except Exception as e:
            print(f"Error parsing RSS feed {feed_url}: {e}")
            return []
    
    def _clean_summary(self, summary: str) -> str:
        """
        Clean HTML from summary text
        
        Parameters:
        summary (str): Summary text with potential HTML
        
        Returns:
        str: Cleaned summary text
        """
        # Remove HTML tags
        soup = BeautifulSoup(summary, "html.parser")
        clean_text = soup.get_text()
        
        # Limit length
        if len(clean_text) > 200:
            clean_text = clean_text[:200] + "..."
        
        return clean_text.strip()
    
    def _generate_sample_articles(self, categories: List[str]) -> List[Dict[str, Any]]:
        """
        Generate sample articles for demonstration
        
        Parameters:
        categories (list): List of categories
        
        Returns:
        list: Sample articles
        """
        sample_articles = []
        
        for category in categories:
            for i in range(3):  # 3 articles per category
                article = {
                    "title": f"Latest {category.title()} Development - {i+1}",
                    "url": f"https://example.com/{category}/article-{i+1}",
                    "summary": f"This is a sample article about recent developments in {category}. "
                              f"It covers important trends and innovations in the field.",
                    "published": (datetime.now() - timedelta(days=i)).strftime("%Y-%m-%d"),
                    "category": category,
                    "source": "Sample News Source"
                }
                sample_articles.append(article)
        
        return sample_articles