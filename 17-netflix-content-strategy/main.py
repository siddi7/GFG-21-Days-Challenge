"""Main script for Netflix Content Strategy Analysis"""

import argparse
import pandas as pd
import numpy as np
import json
import os
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import cosine_similarity

def load_data(filepath):
    """Load Netflix content data"""
    try:
        df = pd.read_csv(filepath)
        return df
    except FileNotFoundError:
        # Generate sample data if file not found
        return generate_sample_data()

def generate_sample_data():
    """Generate sample Netflix data for demonstration"""
    np.random.seed(42)
    n_samples = 1000
    
    # Generate sample data
    data = {
        'show_id': [f's{i}' for i in range(n_samples)],
        'type': np.random.choice(['Movie', 'TV Show'], n_samples),
        'title': [f'Show {i}' for i in range(n_samples)],
        'director': [f'Director {i%50}' for i in range(n_samples)],
        'cast': [f'Actor {(i+j)%100}' for i in range(n_samples) for j in range(5)][:n_samples],
        'country': np.random.choice(['United States', 'India', 'United Kingdom', 'Canada', 'France'], n_samples),
        'date_added': pd.date_range('2015-01-01', periods=n_samples, freq='D').strftime('%B %d, %Y'),
        'release_year': np.random.randint(1990, 2023, n_samples),
        'rating': np.random.choice(['TV-MA', 'TV-14', 'TV-PG', 'R', 'PG-13', 'PG', 'G'], n_samples),
        'duration': [f'{np.random.randint(80, 180)} min' if np.random.random() > 0.3 else f'{np.random.randint(1, 10)} Seasons' for _ in range(n_samples)],
        'listed_in': np.random.choice(['Dramas,Independent Movies', 'Comedies', 'Action & Adventure', 'Documentaries', 'Horror Movies', 'Romantic Movies', 'Thrillers'], n_samples),
        'description': [f'A compelling story about {np.random.choice(["love", "adventure", "mystery", "family", "friendship", "survival"])}' for _ in range(n_samples)]
    }
    
    return pd.DataFrame(data)

def analyze_content(df):
    """Analyze content distribution and trends"""
    # Content type distribution
    type_dist = df['type'].value_counts()
    
    # Genre analysis
    genres = df['listed_in'].str.split(',').explode().str.strip()
    genre_dist = genres.value_counts().head(10)
    
    # Release year analysis
    year_dist = df['release_year'].value_counts().sort_index()
    
    # Country distribution
    country_dist = df['country'].value_counts().head(10)
    
    # Rating distribution
    rating_dist = df['rating'].value_counts()
    
    return {
        'type_distribution': type_dist.to_dict(),
        'genre_distribution': genre_dist.to_dict(),
        'year_distribution': year_dist.to_dict(),
        'country_distribution': country_dist.to_dict(),
        'rating_distribution': rating_dist.to_dict()
    }

def cluster_content(df, n_clusters=5):
    """Cluster content using K-means"""
    # Feature engineering
    df_features = df.copy()
    
    # Extract numerical features
    df_features['duration_num'] = df_features['duration'].str.extract('(\d+)').astype(float)
    df_features['release_year'] = pd.to_numeric(df_features['release_year'], errors='coerce')
    
    # Encode categorical features
    type_dummies = pd.get_dummies(df_features['type'], prefix='type')
    rating_dummies = pd.get_dummies(df_features['rating'], prefix='rating')
    
    # Combine features
    feature_cols = ['duration_num', 'release_year']
    X = pd.concat([df_features[feature_cols], type_dummies, rating_dummies], axis=1)
    X = X.fillna(0)
    
    # Standardize features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Apply K-means clustering
    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    clusters = kmeans.fit_predict(X_scaled)
    
    df_features['cluster'] = clusters
    
    # Analyze clusters
    cluster_analysis = {}
    for i in range(n_clusters):
        cluster_data = df_features[df_features['cluster'] == i]
        cluster_analysis[f'cluster_{i}'] = {
            'size': len(cluster_data),
            'avg_release_year': cluster_data['release_year'].mean(),
            'dominant_types': cluster_data['type'].value_counts().to_dict(),
            'dominant_ratings': cluster_data['rating'].value_counts().to_dict()
        }
    
    return df_features[['show_id', 'title', 'cluster']], cluster_analysis

def identify_content_gaps(df):
    """Identify gaps in content offerings"""
    # Analyze genre distribution
    genres = df['listed_in'].str.split(',').explode().str.strip()
    genre_counts = genres.value_counts()
    
    # Identify underrepresented genres (bottom 20%)
    threshold = np.percentile(genre_counts.values, 20)
    underrepresented_genres = genre_counts[genre_counts <= threshold].index.tolist()
    
    # Analyze by country
    country_counts = df['country'].value_counts()
    threshold_country = np.percentile(country_counts.values, 20)
    underrepresented_countries = country_counts[country_counts <= threshold_country].index.tolist()
    
    # Analyze by release year (older content)
    recent_threshold = 2015
    older_content = df[df['release_year'] < recent_threshold]
    older_content_genres = older_content['listed_in'].str.split(',').explode().str.strip()
    older_genre_counts = older_content_genres.value_counts()
    
    return {
        'underrepresented_genres': underrepresented_genres,
        'underrepresented_countries': underrepresented_countries,
        'older_content_genres': older_genre_counts.head(10).to_dict()
    }

def generate_recommendations(df, gaps):
    """Generate content acquisition recommendations"""
    recommendations = []
    
    # Recommendation 1: Acquire content in underrepresented genres
    for genre in gaps['underrepresented_genres'][:5]:
        recommendations.append({
            'type': 'genre_acquisition',
            'target': genre,
            'priority': 'high',
            'reasoning': f'Low representation of {genre} content in current catalog'
        })
    
    # Recommendation 2: Expand content from underrepresented countries
    for country in gaps['underrepresented_countries'][:3]:
        recommendations.append({
            'type': 'regional_expansion',
            'target': country,
            'priority': 'medium',
            'reasoning': f'Limited content from {country} in current catalog'
        })
    
    # Recommendation 3: Refresh older content
    for genre, count in list(gaps['older_content_genres'].items())[:3]:
        recommendations.append({
            'type': 'content_refresh',
            'target': genre,
            'priority': 'medium',
            'reasoning': f'High volume of older {genre} content may need refresh'
        })
    
    return recommendations

def main():
    parser = argparse.ArgumentParser(description="Netflix Content Strategy Analysis")
    parser.add_argument("--mode", choices=["analyze", "recommend"], default="analyze")
    parser.add_argument("--data_path", type=str, default="data/netflix_titles.csv")
    
    args = parser.parse_args()
    
    # Load data
    print("Loading Netflix content data...")
    df = load_data(args.data_path)
    print(f"Loaded {len(df)} titles")
    
    if args.mode == "analyze":
        # Analyze content
        print("Analyzing content distribution...")
        analysis = analyze_content(df)
        
        # Cluster content
        print("Clustering content...")
        clustered_data, cluster_analysis = cluster_content(df)
        
        # Identify gaps
        print("Identifying content gaps...")
        gaps = identify_content_gaps(df)
        
        # Save results
        results = {
            'content_analysis': analysis,
            'cluster_analysis': cluster_analysis,
            'content_gaps': gaps
        }
        
        # Create output directory
        os.makedirs('outputs', exist_ok=True)
        
        with open('outputs/analysis_results.json', 'w') as f:
            json.dump(results, f, indent=2, default=str)
        
        print("Analysis complete. Results saved to outputs/analysis_results.json")
        
    elif args.mode == "recommend":
        # Identify gaps
        gaps = identify_content_gaps(df)
        
        # Generate recommendations
        recommendations = generate_recommendations(df, gaps)
        
        # Save recommendations
        os.makedirs('outputs', exist_ok=True)
        
        with open('outputs/recommendations.json', 'w') as f:
            json.dump(recommendations, f, indent=2)
        
        print("Recommendations generated. Results saved to outputs/recommendations.json")
        
        # Print recommendations
        print("\nContent Acquisition Recommendations:")
        for i, rec in enumerate(recommendations, 1):
            print(f"{i}. [{rec['priority'].upper()}] {rec['type']}: {rec['target']}")
            print(f"   Reason: {rec['reasoning']}\n")

if __name__ == "__main__":
    main()