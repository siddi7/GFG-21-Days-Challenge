"""Streamlit Web Interface for Netflix Content Strategy Analysis"""

import streamlit as st
import pandas as pd
import numpy as np
import json
import plotly.express as px
import plotly.graph_objects as go
from main import load_data, analyze_content, cluster_content, identify_content_gaps, generate_recommendations

# Page config
st.set_page_config(
    page_title="Netflix Content Strategy Analysis",
    page_icon="🎬",
    layout="wide"
)

# Title
st.title("🎬 Netflix Content Strategy Analysis")
st.markdown("""
This tool analyzes Netflix content to identify trends, gaps, and opportunities for content acquisition.
""")

# Load data
@st.cache_data
def load_cached_data():
    return load_data("data/netflix_titles.csv")

try:
    df = load_cached_data()
    st.success(f"Loaded {len(df)} Netflix titles")
except Exception as e:
    st.error(f"Error loading data: {e}")
    st.stop()

# Sidebar
with st.sidebar:
    st.header("⚙️ Analysis Options")
    analysis_type = st.radio(
        "Select Analysis:",
        ["Content Overview", "Trend Analysis", "Content Clustering", "Gap Analysis", "Recommendations"]
    )

# Main content
if analysis_type == "Content Overview":
    st.header("📚 Content Overview")
    
    # Content type distribution
    type_dist = df['type'].value_counts()
    fig_type = px.pie(values=type_dist.values, names=type_dist.index, title="Content Type Distribution")
    st.plotly_chart(fig_type)
    
    # Genre analysis
    genres = df['listed_in'].str.split(',').explode().str.strip()
    genre_dist = genres.value_counts().head(15)
    fig_genre = px.bar(x=genre_dist.values, y=genre_dist.index, orientation='h', 
                       title="Top 15 Genres")
    fig_genre.update_layout(xaxis_title="Number of Titles", yaxis_title="Genre")
    st.plotly_chart(fig_genre)
    
    # Release year analysis
    year_dist = df['release_year'].value_counts().sort_index()
    fig_year = px.line(x=year_dist.index, y=year_dist.values, title="Content by Release Year")
    fig_year.update_layout(xaxis_title="Year", yaxis_title="Number of Titles")
    st.plotly_chart(fig_year)

elif analysis_type == "Trend Analysis":
    st.header("📈 Trend Analysis")
    
    # Country distribution
    country_dist = df['country'].value_counts().head(15)
    fig_country = px.bar(x=country_dist.values, y=country_dist.index, orientation='h',
                         title="Top 15 Countries by Content Production")
    fig_country.update_layout(xaxis_title="Number of Titles", yaxis_title="Country")
    st.plotly_chart(fig_country)
    
    # Rating distribution
    rating_dist = df['rating'].value_counts()
    fig_rating = px.pie(values=rating_dist.values, names=rating_dist.index, title="Content Rating Distribution")
    st.plotly_chart(fig_rating)
    
    # Duration analysis
    df_duration = df.copy()
    df_duration['duration_num'] = df_duration['duration'].str.extract('(\d+)').astype(float)
    fig_duration = px.histogram(df_duration, x='duration_num', title="Content Duration Distribution",
                                labels={'duration_num': 'Duration (minutes)'})
    st.plotly_chart(fig_duration)

elif analysis_type == "Content Clustering":
    st.header("🔍 Content Clustering")
    
    # Perform clustering
    with st.spinner("Clustering content..."):
        clustered_data, cluster_analysis = cluster_content(df, n_clusters=5)
    
    # Cluster distribution
    cluster_counts = clustered_data['cluster'].value_counts().sort_index()
    fig_clusters = px.bar(x=cluster_counts.index, y=cluster_counts.values,
                          title="Content Clusters Distribution")
    fig_clusters.update_layout(xaxis_title="Cluster", yaxis_title="Number of Titles")
    st.plotly_chart(fig_clusters)
    
    # Cluster characteristics
    st.subheader("Cluster Characteristics")
    for cluster_id, cluster_info in cluster_analysis.items():
        with st.expander(f"Cluster {cluster_id[-1]} ({cluster_info['size']} titles)"):
            st.write(f"**Average Release Year:** {cluster_info['avg_release_year']:.1f}")
            
            st.write("**Dominant Content Types:**")
            for ctype, count in cluster_info['dominant_types'].items():
                st.write(f"  - {ctype}: {count}")
            
            st.write("**Dominant Ratings:**")
            for rating, count in cluster_info['dominant_ratings'].items():
                st.write(f"  - {rating}: {count}")

elif analysis_type == "Gap Analysis":
    st.header("🕳️ Content Gap Analysis")
    
    # Identify gaps
    with st.spinner("Analyzing content gaps..."):
        gaps = identify_content_gaps(df)
    
    # Underrepresented genres
    st.subheader("Underrepresented Genres")
    underrepresented_genres = gaps['underrepresented_genres']
    if underrepresented_genres:
        cols = st.columns(3)
        for i, genre in enumerate(underrepresented_genres[:9]):
            with cols[i % 3]:
                st.metric(f"Genre {i+1}", genre)
    else:
        st.info("No significant gaps identified in genres")
    
    # Underrepresented countries
    st.subheader("Underrepresented Countries")
    underrepresented_countries = gaps['underrepresented_countries']
    if underrepresented_countries:
        cols = st.columns(3)
        for i, country in enumerate(underrepresented_countries[:9]):
            with cols[i % 3]:
                st.metric(f"Country {i+1}", country)
    else:
        st.info("No significant gaps identified in countries")
    
    # Older content genres
    st.subheader("Genres with High Volume of Older Content")
    older_content_genres = gaps['older_content_genres']
    if older_content_genres:
        older_df = pd.DataFrame(list(older_content_genres.items()), 
                               columns=['Genre', 'Count'])
        st.dataframe(older_df)
    else:
        st.info("No older content identified")

elif analysis_type == "Recommendations":
    st.header("💡 Content Acquisition Recommendations")
    
    # Identify gaps and generate recommendations
    with st.spinner("Generating recommendations..."):
        gaps = identify_content_gaps(df)
        recommendations = generate_recommendations(df, gaps)
    
    # Display recommendations
    if recommendations:
        for i, rec in enumerate(recommendations, 1):
            priority_color = {
                'high': '🔴',
                'medium': '🟡',
                'low': '🟢'
            }.get(rec['priority'], '⚪')
            
            st.subheader(f"{priority_color} Recommendation {i}: {rec['type'].replace('_', ' ').title()}")
            st.write(f"**Target:** {rec['target']}")
            st.write(f"**Reasoning:** {rec['reasoning']}")
            st.markdown("---")
    else:
        st.info("No recommendations generated")

# Information section
st.markdown("---")
st.markdown("""
### 📊 About This Analysis

This tool provides insights into Netflix's content strategy by analyzing:

1. **Content Distribution**: Types, genres, countries, and ratings
2. **Trend Analysis**: Release patterns and content evolution
3. **Content Clustering**: Grouping similar content for better understanding
4. **Gap Analysis**: Identifying underrepresented areas in the catalog
5. **Recommendations**: Actionable insights for content acquisition

### 🚀 Key Features

- Interactive visualizations for data exploration
- Machine learning clustering for content categorization
- Gap analysis to identify content opportunities
- Actionable recommendations for content strategy
- Real-time analysis of large content catalogs
""")