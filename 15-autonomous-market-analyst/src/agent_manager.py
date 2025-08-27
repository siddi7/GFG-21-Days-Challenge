"""
Agent Manager for Autonomous Market Analyst
"""
from typing import Dict, Any, List
import asyncio
from .data_collector import DataCollector
from .technical_analyst import TechnicalAnalyst
from .sentiment_analyst import SentimentAnalyst
from .risk_assessor import RiskAssessor
from .report_generator import ReportGenerator

class AgentManager:
    def __init__(self):
        """Initialize agent manager with all specialized agents"""
        self.data_collector = DataCollector()
        self.technical_analyst = TechnicalAnalyst()
        self.sentiment_analyst = SentimentAnalyst()
        self.risk_assessor = RiskAssessor()
        self.report_generator = ReportGenerator()
    
    async def analyze_market(self, asset: str, period: str = "1y") -> Dict[str, Any]:
        """
        Conduct comprehensive market analysis for an asset
        
        Parameters:
        asset (str): Asset symbol to analyze
        period (str): Time period for analysis
        
        Returns:
        dict: Market analysis results
        """
        print(f"Starting market analysis for: {asset}")
        
        # Step 1: Data collector gathers market data
        print("Step 1: Collecting market data...")
        market_data = await self.data_collector.collect_data(asset, period)
        
        # Step 2: Technical analyst performs technical analysis
        print("Step 2: Performing technical analysis...")
        technical_analysis = await self.technical_analyst.analyze(market_data)
        
        # Step 3: Sentiment analyst analyzes news sentiment
        print("Step 3: Analyzing market sentiment...")
        sentiment_analysis = await self.sentiment_analyst.analyze(market_data)
        
        # Step 4: Risk assessor evaluates risk factors
        print("Step 4: Assessing risk factors...")
        risk_assessment = await self.risk_assessor.assess(market_data, technical_analysis)
        
        # Step 5: Report generator creates comprehensive report
        print("Step 5: Generating market report...")
        report = await self.report_generator.generate(
            asset, 
            market_data, 
            technical_analysis, 
            sentiment_analysis, 
            risk_assessment
        )
        
        return {
            "asset": asset,
            "period": period,
            "market_data": market_data,
            "technical_analysis": technical_analysis,
            "sentiment_analysis": sentiment_analysis,
            "risk_assessment": risk_assessment,
            "report": report
        }
    
    def get_agent_status(self) -> Dict[str, str]:
        """
        Get status of all agents
        
        Returns:
        dict: Status of each agent
        """
        return {
            "data_collector": "active",
            "technical_analyst": "active",
            "sentiment_analyst": "active",
            "risk_assessor": "active",
            "report_generator": "active"
        }