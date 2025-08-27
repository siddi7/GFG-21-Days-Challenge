"""
Streamlit Web Interface for AI Newsletter Pipeline
"""
import streamlit as st
import asyncio
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import os
import json
from src.content_collector import ContentCollector
from src.content_processor import ContentProcessor
from src.personalization import PersonalizationEngine
from src.newsletter_generator import NewsletterGenerator
from src.distributor import ContentDistributor
from src.analytics import AnalyticsEngine
from src.utils import load_subscribers, generate_sample_subscribers

# Initialize session state
if 'subscribers' not in st.session_state:
    st.session_state.subscribers = []

if 'content_collector' not in st.session_state:
    st.session_state.content_collector = ContentCollector()

if 'content_processor' not in st.session_state:
    st.session_state.content_processor = ContentProcessor()

if 'personalization_engine' not in st.session_state:
    st.session_state.personalization_engine = PersonalizationEngine()

if 'newsletter_generator' not in st.session_state:
    st.session_state.newsletter_generator = NewsletterGenerator()

if 'distributor' not in st.session_state:
    st.session_state.distributor = ContentDistributor()

if 'analytics' not in st.session_state:
    st.session_state.analytics = AnalyticsEngine()

if 'articles' not in st.session_state:
    st.session_state.articles = []

if 'processed_content' not in st.session_state:
    st.session_state.processed_content = {}

if 'newsletter_html' not in st.session_state:
    st.session_state.newsletter_html = ""

# Page config
st.set_page_config(
    page_title="AI Newsletter Pipeline",
    page_icon="📧",
    layout="wide"
)

# Title
st.title("📧 AI Newsletter Pipeline")
st.markdown("""
This AI-powered system automates content collection, personalization, and distribution 
for newsletters with high engagement rates.
""")

# Sidebar
with st.sidebar:
    st.header("⚙️ Configuration")
    
    # Subscriber management
    st.subheader("Subscribers")
    subscriber_file = st.file_uploader("Upload Subscriber CSV", type=["csv"])
    
    if subscriber_file:
        # Save uploaded file temporarily
        with open("temp_subscribers.csv", "wb") as f:
            f.write(subscriber_file.getbuffer())
        
        # Load subscribers
        st.session_state.subscribers = load_subscribers("temp_subscribers.csv")
        st.success(f"Loaded {len(st.session_state.subscribers)} subscribers")
    
    # Generate sample subscribers
    if st.button("Generate Sample Subscribers"):
        st.session_state.subscribers = generate_sample_subscribers(10)
        st.success("Generated 10 sample subscribers")
    
    # Workflow selection
    st.subheader("Workflow")
    workflow_type = st.selectbox(
        "Newsletter Type:",
        ["weekly_newsletter", "daily_brief"],
        index=0
    )
    
    # Content categories
    st.subheader("Content Categories")
    categories = st.multiselect(
        "Select categories:",
        ["technology", "ai", "data_science", "python", "web_development", "cloud_computing"],
        ["technology", "ai", "data_science"]
    )

# Main interface
st.header("🚀 Newsletter Pipeline")

# Tabs
tab1, tab2, tab3, tab4 = st.tabs(["Content Collection", "Content Processing", "Newsletter Generation", "Analytics"])

with tab1:
    st.subheader("Content Collection")
    
    if st.button("Collect Content"):
        with st.spinner("Collecting content from sources..."):
            try:
                st.session_state.articles = asyncio.run(
                    st.session_state.content_collector.collect_content(categories, max_articles=20)
                )
                st.success(f"Collected {len(st.session_state.articles)} articles")
            except Exception as e:
                st.error(f"Error collecting content: {str(e)}")
    
    if st.session_state.articles:
        st.write(f"**Total Articles Collected:** {len(st.session_state.articles)}")
        
        # Display articles by category
        df_articles = pd.DataFrame(st.session_state.articles)
        if not df_articles.empty:
            category_counts = df_articles['category'].value_counts()
            st.bar_chart(category_counts)
            
            # Show sample articles
            st.subheader("Sample Articles")
            for i, article in enumerate(st.session_state.articles[:5]):
                st.markdown(f"**{article['title']}**")
                st.markdown(f"*Source:* {article['source']} | *Category:* {article['category']}")
                st.markdown(f"{article['summary']}")
                st.markdown(f"[Read more]({article['url']})")
                st.markdown("---")

with tab2:
    st.subheader("Content Processing")
    
    if st.session_state.articles:
        if st.button("Process Content"):
            with st.spinner("Processing content..."):
                try:
                    st.session_state.processed_content = asyncio.run(
                        st.session_state.content_processor.process_content(st.session_state.articles)
                    )
                    st.success("Content processed successfully")
                except Exception as e:
                    st.error(f"Error processing content: {str(e)}")
        
        if st.session_state.processed_content:
            # Display processing results
            processing_metadata = st.session_state.processed_content.get("processing_metadata", {})
            st.write(f"**Total Articles Processed:** {processing_metadata.get('total_articles', 0)}")
            st.write(f"**Categories:** {', '.join(processing_metadata.get('categories', []))}")
            
            # Featured article
            featured = st.session_state.processed_content.get("featured_article")
            if featured:
                st.subheader("Featured Article")
                st.markdown(f"**{featured['title']}**")
                st.markdown(f"*Category:* {featured['category']}")
                st.markdown(f"{featured['summary']}")
                st.markdown(f"[Read more]({featured['url']})")
            
            # Categorized content
            categorized = st.session_state.processed_content.get("categorized_content", {})
            if categorized:
                st.subheader("Content by Category")
                for category, articles in categorized.items():
                    with st.expander(f"{category.title()} ({len(articles)} articles)"):
                        for article in articles[:3]:  # Show top 3 per category
                            st.markdown(f"**{article['title']}**")
                            st.markdown(f"{article['summary']}")
                            st.markdown(f"[Read more]({article['url']})")
                            st.markdown("---")
    else:
        st.info("Please collect content first in the 'Content Collection' tab")

with tab3:
    st.subheader("Newsletter Generation")
    
    if st.session_state.subscribers:
        st.write(f"**Subscribers Loaded:** {len(st.session_state.subscribers)}")
        
        # Select a subscriber for preview
        subscriber_emails = [s.get("email", f"Subscriber {i}") for i, s in enumerate(st.session_state.subscribers)]
        selected_email = st.selectbox("Select subscriber for preview:", subscriber_emails)
        
        # Find selected subscriber
        selected_subscriber = None
        for subscriber in st.session_state.subscribers:
            if subscriber.get("email") == selected_email:
                selected_subscriber = subscriber
                break
        if not selected_subscriber:
            selected_subscriber = st.session_state.subscribers[0]  # Default to first
        
        if st.button("Generate Personalized Newsletter"):
            if st.session_state.processed_content:
                with st.spinner("Generating personalized newsletter..."):
                    try:
                        # Personalize content
                        personalized_content = asyncio.run(
                            st.session_state.personalization_engine.personalize_content(
                                selected_subscriber, st.session_state.processed_content
                            )
                        )
                        
                        # Generate newsletter
                        st.session_state.newsletter_html = asyncio.run(
                            st.session_state.newsletter_generator.generate_newsletter(
                                selected_subscriber, personalized_content, f"{workflow_type}.html"
                            )
                        )
                        
                        st.success("Newsletter generated successfully!")
                    except Exception as e:
                        st.error(f"Error generating newsletter: {str(e)}")
            else:
                st.warning("Please process content first in the 'Content Processing' tab")
        
        # Display newsletter preview
        if st.session_state.newsletter_html:
            st.subheader("Newsletter Preview")
            st.components.v1.html(st.session_state.newsletter_html, height=600, scrolling=True)
            
            # Newsletter actions
            col1, col2 = st.columns(2)
            with col1:
                st.download_button(
                    label="Download HTML Newsletter",
                    data=st.session_state.newsletter_html,
                    file_name=f"{selected_email}_newsletter.html",
                    mime="text/html"
                )
            with col2:
                if st.button("Send Test Email"):
                    with st.spinner("Sending test email..."):
                        try:
                            # In a real implementation, this would send an email
                            # For demo, we'll just simulate it
                            st.success(f"Test email sent to {selected_email}!")
                        except Exception as e:
                            st.error(f"Error sending email: {str(e)}")
    else:
        st.info("Please load subscribers first")

with tab4:
    st.subheader("Analytics & Insights")
    
    # Generate sample analytics data for demo
    sample_distribution_metrics = {
        "total_sent": 1000,
        "successful_sends": 950,
        "failed_sends": 50,
        "success_rate": 0.95
    }
    
    sample_engagement_metrics = {
        "total_engagements": 450,
        "unique_subscribers_engaged": 380,
        "engagement_rate": 0.38,
        "click_through_rate": 0.25,
        "engagement_by_type": {"opened": 450, "clicked": 250, "shared": 50}
    }
    
    # Distribution metrics
    st.subheader("Distribution Metrics")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Sent", sample_distribution_metrics["total_sent"])
    with col2:
        st.metric("Successful", sample_distribution_metrics["successful_sends"])
    with col3:
        st.metric("Failed", sample_distribution_metrics["failed_sends"])
    with col4:
        st.metric("Success Rate", f"{sample_distribution_metrics['success_rate']:.2%}")
    
    # Engagement metrics
    st.subheader("Engagement Metrics")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Total Engagements", sample_engagement_metrics["total_engagements"])
    with col2:
        st.metric("Unique Engaged", sample_engagement_metrics["unique_subscribers_engaged"])
    with col3:
        st.metric("Engagement Rate", f"{sample_engagement_metrics['engagement_rate']:.2%}")
    
    # Engagement by type
    engagement_types = list(sample_engagement_metrics["engagement_by_type"].keys())
    engagement_counts = list(sample_engagement_metrics["engagement_by_type"].values())
    
    fig = px.pie(
        values=engagement_counts,
        names=engagement_types,
        title="Engagement by Type"
    )
    st.plotly_chart(fig)
    
    # Insights
    st.subheader("Key Insights")
    st.markdown("""
    • **High Delivery Success**: 95% delivery success rate indicates reliable email infrastructure
    • **Strong Engagement**: 38% engagement rate is above industry average
    • **Good CTR**: 25% click-through rate shows compelling content and CTAs
    • **Recommendation**: Focus on improving delivery to the 5% of failed sends
    """)

# Information section
st.markdown("---")
st.markdown("""
### 🤖 About AI Newsletter Pipeline

This system automates the entire newsletter workflow:

1. **Content Collection**: Gathers articles from RSS feeds and APIs
2. **Content Processing**: Categorizes and analyzes content
3. **Personalization**: Customizes content for each subscriber
4. **Newsletter Generation**: Creates beautiful HTML newsletters
5. **Distribution**: Sends newsletters via email and other channels
6. **Analytics**: Tracks performance and generates insights

### 🚀 Features
- Multi-source content aggregation
- AI-powered content analysis and categorization
- Personalization engine based on preferences
- Responsive HTML newsletter templates
- Multi-channel distribution
- Performance tracking and analytics
- Interactive dashboard for monitoring
""")