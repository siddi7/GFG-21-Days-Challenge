"""
Streamlit Web Interface for Autonomous Market Analyst
"""
import streamlit as st
import asyncio
import json
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from src.agent_manager import AgentManager

# Initialize session state
if 'agent_manager' not in st.session_state:
    st.session_state.agent_manager = AgentManager()

if 'analysis_results' not in st.session_state:
    st.session_state.analysis_results = None

# Page config
st.set_page_config(
    page_title="Autonomous Market Analyst",
    page_icon="📈",
    layout="wide"
)

# Title
st.title("📈 Autonomous Market Analyst")
st.markdown("""
This AI-powered system conducts comprehensive market analysis, generates investment insights, 
predicts trends, and assesses risks for any asset.
""")

# Sidebar
with st.sidebar:
    st.header("⚙️ Configuration")
    
    # Asset input
    asset = st.text_input("Asset Symbol:", value="AAPL")
    
    # Period selection
    period = st.selectbox(
        "Analysis Period:",
        ["1mo", "3mo", "6mo", "1y", "2y", "5y", "10y", "ytd", "max"],
        index=3  # Default to 1y
    )
    
    # Agent status
    st.subheader("Agent Status")
    agent_status = st.session_state.agent_manager.get_agent_status()
    for agent, status in agent_status.items():
        st.markdown(f"**{agent.replace('_', ' ').title()}**: {status}")

# Main interface
st.header("🔍 Market Analysis")

# Analysis button
if st.button("Analyze Market", type="primary") and asset:
    with st.spinner("Market analysts are working... This may take a moment."):
        try:
            # Run analysis
            analysis_results = asyncio.run(
                st.session_state.agent_manager.analyze_market(asset, period)
            )
            
            # Store results
            st.session_state.analysis_results = analysis_results
            
            st.success("Market analysis completed successfully!")
        except Exception as e:
            st.error(f"Error conducting market analysis: {str(e)}")

# Display results
if st.session_state.analysis_results:
    results = st.session_state.analysis_results
    
    # Key metrics
    st.header("📊 Key Metrics")
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        current_price = results['technical_analysis'].get('current_price', 0)
        st.metric("Current Price", f"${current_price:.2f}")
    
    with col2:
        price_change = results['technical_analysis'].get('price_change_percent', 0)
        st.metric("Price Change", f"{price_change:+.2f}%", 
                 delta_color="normal" if price_change >= 0 else "inverse")
    
    with col3:
        sentiment = results['sentiment_analysis'].get('overall_sentiment', 0)
        st.metric("Sentiment", f"{sentiment:.2f}", 
                 delta_color="normal" if sentiment >= 0 else "inverse")
    
    with col4:
        risk_level = results['risk_assessment'].get('risk_level', 'unknown')
        risk_score = results['risk_assessment'].get('risk_score', 0)
        st.metric("Risk Level", risk_level.title(), f"Score: {risk_score:.2f}")
    
    # Price chart
    st.header("📈 Price History")
    price_history = results['market_data'].get('price_history', {})
    if price_history:
        dates = list(price_history.keys())
        prices = list(price_history.values())
        
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=dates,
            y=prices,
            mode='lines+markers',
            name='Price',
            line=dict(width=2),
            marker=dict(size=4)
        ))
        
        fig.update_layout(
            title=f"{asset} Price History",
            xaxis_title="Date",
            yaxis_title="Price ($)",
            hovermode='x unified'
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    # Detailed analysis
    st.header("📋 Detailed Analysis")
    
    # Tabs for different sections
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "Executive Summary", "Technical Analysis", "Sentiment Analysis", 
        "Risk Assessment", "Recommendations"
    ])
    
    with tab1:
        st.markdown(results['report']['executive_summary'])
    
    with tab2:
        st.markdown(results['report']['technical_analysis'])
        
        # Technical indicators chart
        ma_data = results['technical_analysis'].get('moving_averages', {})
        if ma_data:
            st.subheader("Moving Averages")
            ma_fig = go.Figure()
            ma_fig.add_trace(go.Indicator(
                mode="number+gauge",
                value=ma_data.get('ma_7', 0),
                domain={'x': [0, 1], 'y': [0.5, 1]},
                title={'text': "7-Day MA"},
                gauge={'axis': {'range': [None, current_price * 1.2]}}
            ))
            ma_fig.add_trace(go.Indicator(
                mode="number+gauge",
                value=ma_data.get('ma_30', 0),
                domain={'x': [0, 1], 'y': [0, 0.5]},
                title={'text': "30-Day MA"},
                gauge={'axis': {'range': [None, current_price * 1.2]}}
            ))
            st.plotly_chart(ma_fig, use_container_width=True)
    
    with tab3:
        st.markdown(results['report']['sentiment_analysis'])
        
        # Sentiment gauge
        sentiment_score = results['sentiment_analysis'].get('overall_sentiment', 0)
        sentiment_fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=sentiment_score,
            domain={'x': [0, 1], 'y': [0, 1]},
            title={'text': "Market Sentiment"},
            gauge={
                'axis': {'range': [-1, 1]},
                'bar': {'color': "green" if sentiment_score > 0 else "red"},
                'steps': [
                    {'range': [-1, -0.3], 'color': "red"},
                    {'range': [-0.3, 0.3], 'color': "yellow"},
                    {'range': [0.3, 1], 'color': "green"}
                ],
                'threshold': {
                    'line': {'color': "black", 'width': 4},
                    'thickness': 0.75,
                    'value': sentiment_score
                }
            }
        ))
        st.plotly_chart(sentiment_fig, use_container_width=True)
    
    with tab4:
        st.markdown(results['report']['risk_assessment'])
        
        # Risk components chart
        risk_components = results['risk_assessment'].get('components', {})
        if risk_components:
            component_names = list(risk_components.keys())
            component_scores = [comp.get('score', 0) for comp in risk_components.values()]
            
            risk_fig = px.bar(
                x=component_names,
                y=component_scores,
                labels={'x': 'Risk Component', 'y': 'Risk Score'},
                title='Risk Components'
            )
            risk_fig.update_layout(yaxis_range=[0, 1])
            st.plotly_chart(risk_fig, use_container_width=True)
    
    with tab5:
        st.subheader("Investment Recommendations")
        recommendations = results['report'].get('recommendations', [])
        for i, rec in enumerate(recommendations, 1):
            st.markdown(f"{i}. {rec}")
        
        st.markdown("---")
        st.markdown(results['report']['investment_outlook'])
    
    # Export options
    st.header("💾 Export Results")
    col1, col2 = st.columns(2)
    
    with col1:
        st.download_button(
            label="Download Full Analysis (JSON)",
            data=json.dumps(results, indent=2),
            file_name=f"{asset}_market_analysis.json",
            mime="application/json"
        )
    
    with col2:
        # Format report as text
        from src.utils import format_report
        formatted_report = format_report(results['report'])
        st.download_button(
            label="Download Report (TXT)",
            data=formatted_report,
            file_name=f"{asset}_market_report.txt",
            mime="text/plain"
        )

# Information section
st.markdown("---")
st.markdown("""
### 🤖 About Autonomous Market Analyst

This system uses multiple AI agents to conduct comprehensive market analysis:

1. **Data Collector**: Gathers real-time market data
2. **Technical Analyst**: Performs technical analysis using indicators
3. **Sentiment Analyst**: Analyzes news and social media sentiment
4. **Risk Assessor**: Evaluates various risk factors
5. **Report Generator**: Synthesizes results into comprehensive reports

### 🚀 Features
- Multi-agent coordination for parallel processing
- Real-time market data analysis
- Technical and sentiment analysis
- Risk assessment and management
- Interactive visualizations
- Exportable reports in multiple formats
""")