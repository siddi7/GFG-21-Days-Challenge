"""
Utility Functions for Autonomous Market Analyst
"""
from typing import Dict, Any, List
import json
import os
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

def save_json(data: Any, filepath: str) -> None:
    """
    Save data to JSON file
    
    Parameters:
    data (any): Data to save
    filepath (str): Path to save file
    """
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

def load_json(filepath: str) -> Any:
    """
    Load data from JSON file
    
    Parameters:
    filepath (str): Path to load file
    
    Returns:
    any: Loaded data
    """
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)

def format_report(report: Dict[str, Any]) -> str:
    """
    Format market analysis report as string
    
    Parameters:
    report (dict): Market analysis report
    
    Returns:
    str: Formatted report
    """
    formatted = f"# {report.get('title', 'Market Analysis Report')}\n\n"
    
    sections = [
        ("Executive Summary", report.get("executive_summary", "")),
        ("Company Overview", report.get("company_overview", "")),
        ("Technical Analysis", report.get("technical_analysis", "")),
        ("Sentiment Analysis", report.get("sentiment_analysis", "")),
        ("Risk Assessment", report.get("risk_assessment", "")),
        ("Investment Outlook", report.get("investment_outlook", "")),
        ("Recommendations", "\n".join([f"- {rec}" for rec in report.get("recommendations", [])])),
        ("Disclaimer", report.get("disclaimer", ""))
    ]
    
    for section_title, section_content in sections:
        if section_content:
            formatted += f"\n## {section_title}\n\n{section_content}\n"
    
    return formatted

def calculate_confidence_score(technical_analysis: Dict[str, Any], 
                             sentiment_analysis: Dict[str, Any],
                             risk_assessment: Dict[str, Any]) -> float:
    """
    Calculate overall confidence score for market analysis
    
    Parameters:
    technical_analysis (dict): Technical analysis results
    sentiment_analysis (dict): Sentiment analysis results
    risk_assessment (dict): Risk assessment results
    
    Returns:
    float: Confidence score between 0 and 1
    """
    # Extract relevant scores
    tech_confidence = 0.8  # Technical analysis is generally reliable
    sentiment_confidence = sentiment_analysis.get("confidence", 0.5)
    risk_confidence = 1.0 - risk_assessment.get("risk_score", 0.5)  # Lower risk = higher confidence
    
    # Weighted average (40% technical, 30% sentiment, 30% risk)
    confidence = 0.4 * tech_confidence + 0.3 * sentiment_confidence + 0.3 * risk_confidence
    return confidence

def generate_price_chart(price_history: Dict[str, float], 
                        forecast: List[float] = None,
                        confidence_intervals: Dict[str, List[float]] = None,
                        filename: str = "price_chart.png") -> str:
    """
    Generate price chart visualization
    
    Parameters:
    price_history (dict): Historical price data
    forecast (list): Forecasted prices
    confidence_intervals (dict): Confidence intervals for forecast
    filename (str): Output filename
    
    Returns:
    str: Path to generated chart
    """
    # Convert to pandas DataFrame
    dates = list(price_history.keys())
    prices = list(price_history.values())
    
    df = pd.DataFrame({
        'date': pd.to_datetime(dates),
        'price': prices
    })
    
    # Create plot
    plt.figure(figsize=(12, 6))
    sns.set_style("whitegrid")
    
    # Plot historical prices
    plt.plot(df['date'], df['price'], marker='o', linewidth=2, label='Historical Prices')
    
    # Plot forecast if available
    if forecast and len(forecast) > 0:
        # Generate forecast dates
        last_date = df['date'].iloc[-1]
        forecast_dates = [last_date + pd.Timedelta(days=i+1) for i in range(len(forecast))]
        
        plt.plot(forecast_dates, forecast, linestyle='--', linewidth=2, 
                color='red', label='Forecast')
        
        # Plot confidence intervals if available
        if confidence_intervals:
            upper = confidence_intervals.get("upper", [])
            lower = confidence_intervals.get("lower", [])
            
            if upper and lower:
                plt.fill_between(forecast_dates, lower, upper, 
                               alpha=0.2, color='red', label='Confidence Interval')
    
    plt.title('Price History and Forecast')
    plt.xlabel('Date')
    plt.ylabel('Price ($)')
    plt.legend()
    plt.xticks(rotation=45)
    plt.tight_layout()
    
    # Save plot
    chart_path = os.path.join("outputs", filename)
    os.makedirs(os.path.dirname(chart_path), exist_ok=True)
    plt.savefig(chart_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    return chart_path

def calculate_portfolio_metrics(assets: List[Dict[str, Any]]) -> Dict[str, float]:
    """
    Calculate portfolio metrics for multiple assets
    
    Parameters:
    assets (list): List of asset analysis results
    
    Returns:
    dict: Portfolio metrics
    """
    if not assets:
        return {}
    
    # Extract metrics for each asset
    returns = []
    risks = []
    sharpe_ratios = []
    
    for asset in assets:
        tech_analysis = asset.get("technical_analysis", {})
        risk_assessment = asset.get("risk_assessment", {})
        
        # Calculate return (simplified as price change)
        price_change = tech_analysis.get("price_change_percent", 0) / 100
        
        # Extract risk
        risk_score = risk_assessment.get("risk_score", 0.5)
        
        # Calculate Sharpe ratio (simplified)
        sharpe = price_change / risk_score if risk_score > 0 else 0
        
        returns.append(price_change)
        risks.append(risk_score)
        sharpe_ratios.append(sharpe)
    
    # Portfolio metrics (equal weighting)
    portfolio_return = np.mean(returns) if returns else 0
    portfolio_risk = np.mean(risks) if risks else 0
    portfolio_sharpe = np.mean(sharpe_ratios) if sharpe_ratios else 0
    
    return {
        "expected_return": round(portfolio_return, 4),
        "risk": round(portfolio_risk, 4),
        "sharpe_ratio": round(portfolio_sharpe, 4),
        "num_assets": len(assets)
    }