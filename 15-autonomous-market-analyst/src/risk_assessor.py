"""
Risk Assessor for Autonomous Market Analyst
"""
from typing import Dict, Any, List
import numpy as np

class RiskAssessor:
    def __init__(self):
        """Initialize risk assessor"""
        pass
    
    async def assess(self, market_data: Dict[str, Any], 
                    technical_analysis: Dict[str, Any]) -> Dict[str, Any]:
        """
        Assess risk factors for an asset
        
        Parameters:
        market_data (dict): Market data from data collector
        technical_analysis (dict): Technical analysis results
        
        Returns:
        dict: Risk assessment results
        """
        # Extract relevant data
        financials = market_data.get("financials", {})
        price_history = market_data.get("price_history", {})
        prices = list(price_history.values())
        
        # Calculate risk metrics
        volatility_risk = self._assess_volatility_risk(prices)
        financial_risk = self._assess_financial_risk(financials)
        technical_risk = self._assess_technical_risk(technical_analysis)
        market_risk = self._assess_market_risk(market_data)
        
        # Calculate overall risk score
        risk_score = self._calculate_risk_score(
            volatility_risk, financial_risk, technical_risk, market_risk
        )
        
        # Determine risk level
        risk_level = self._determine_risk_level(risk_score)
        
        # Generate risk recommendations
        recommendations = self._generate_risk_recommendations(
            risk_level, volatility_risk, financial_risk, technical_risk, market_risk
        )
        
        return {
            "risk_score": round(risk_score, 3),
            "risk_level": risk_level,
            "components": {
                "volatility_risk": volatility_risk,
                "financial_risk": financial_risk,
                "technical_risk": technical_risk,
                "market_risk": market_risk
            },
            "recommendations": recommendations
        }
    
    def _assess_volatility_risk(self, prices: List[float]) -> Dict[str, Any]:
        """
        Assess volatility risk
        
        Parameters:
        prices (list): List of prices
        
        Returns:
        dict: Volatility risk assessment
        """
        if len(prices) < 2:
            return {"score": 0.5, "level": "medium", "analysis": "Insufficient data"}
        
        # Calculate price volatility
        returns = np.diff(prices) / prices[:-1]
        volatility = np.std(returns) * np.sqrt(252)  # Annualized volatility
        
        # Risk score based on volatility (0-1 scale)
        # Higher volatility = higher risk
        risk_score = min(1.0, volatility * 5)  # Scale factor
        
        # Determine risk level
        if volatility > 0.3:
            risk_level = "high"
        elif volatility > 0.15:
            risk_level = "medium"
        else:
            risk_level = "low"
        
        analysis = f"Annualized volatility is {volatility:.2f}. "
        if volatility > 0.3:
            analysis += "High price volatility indicates significant risk."
        elif volatility > 0.15:
            analysis += "Moderate price volatility indicates medium risk."
        else:
            analysis += "Low price volatility indicates minimal risk."
        
        return {
            "score": round(risk_score, 3),
            "level": risk_level,
            "volatility": round(volatility, 4),
            "analysis": analysis
        }
    
    def _assess_financial_risk(self, financials: Dict[str, Any]) -> Dict[str, Any]:
        """
        Assess financial risk
        
        Parameters:
        financials (dict): Financial data
        
        Returns:
        dict: Financial risk assessment
        """
        if not financials:
            return {"score": 0.5, "level": "medium", "analysis": "No financial data"}
        
        # Assess based on financial ratios
        pe_ratio = financials.get("pe_ratio", 15)
        debt_equity = financials.get("debt_equity_ratio", 0.5)  # Assume default
        dividend_yield = financials.get("dividend_yield", 0.02)
        
        # Risk score based on P/E ratio (0-1 scale)
        # Higher P/E = higher risk (overvalued)
        pe_risk = min(1.0, max(0, (pe_ratio - 10) / 30))  # Normalize between 10-40
        
        # Risk score based on debt (0-1 scale)
        # Higher debt = higher risk
        debt_risk = min(1.0, debt_equity / 2)  # Normalize (0-2 range)
        
        # Risk score based on dividend (0-1 scale)
        # Lower dividend = higher risk (less stable)
        dividend_risk = min(1.0, max(0, 1 - (dividend_yield / 0.05)))  # Normalize (0-5% range)
        
        # Combined financial risk score
        risk_score = (pe_risk + debt_risk + dividend_risk) / 3
        
        # Determine risk level
        if risk_score > 0.6:
            risk_level = "high"
        elif risk_score > 0.3:
            risk_level = "medium"
        else:
            risk_level = "low"
        
        analysis = f"P/E ratio: {pe_ratio}, Debt/Equity: {debt_equity:.2f}, Dividend Yield: {dividend_yield:.2%}. "
        if risk_score > 0.6:
            analysis += "Financial metrics indicate high risk."
        elif risk_score > 0.3:
            analysis += "Financial metrics indicate medium risk."
        else:
            analysis += "Financial metrics indicate low risk."
        
        return {
            "score": round(risk_score, 3),
            "level": risk_level,
            "metrics": {
                "pe_ratio": pe_ratio,
                "debt_equity": round(debt_equity, 2),
                "dividend_yield": round(dividend_yield, 4)
            },
            "analysis": analysis
        }
    
    def _assess_technical_risk(self, technical_analysis: Dict[str, Any]) -> Dict[str, Any]:
        """
        Assess technical risk
        
        Parameters:
        technical_analysis (dict): Technical analysis results
        
        Returns:
        dict: Technical risk assessment
        """
        if not technical_analysis:
            return {"score": 0.5, "level": "medium", "analysis": "No technical data"}
        
        # Extract technical indicators
        rsi = technical_analysis.get("rsi", 50)
        trend = technical_analysis.get("trend", "neutral")
        volatility = technical_analysis.get("volatility", 0.1)
        
        # Risk score based on RSI (0-1 scale)
        # Extreme RSI values = higher risk
        if rsi:
            if rsi > 70:
                rsi_risk = 0.8  # Overbought
            elif rsi < 30:
                rsi_risk = 0.8  # Oversold
            else:
                rsi_risk = 0.3  # Normal
        else:
            rsi_risk = 0.5
        
        # Risk score based on trend (0-1 scale)
        if trend == "bearish":
            trend_risk = 0.8
        elif trend == "bullish":
            trend_risk = 0.2
        else:
            trend_risk = 0.5
        
        # Risk score based on technical volatility (0-1 scale)
        tech_volatility_risk = min(1.0, volatility * 20) if volatility else 0.5
        
        # Combined technical risk score
        risk_score = (rsi_risk + trend_risk + tech_volatility_risk) / 3
        
        # Determine risk level
        if risk_score > 0.6:
            risk_level = "high"
        elif risk_score > 0.3:
            risk_level = "medium"
        else:
            risk_level = "low"
        
        analysis = f"RSI: {rsi}, Trend: {trend}, Technical Volatility: {volatility:.4f}. "
        if risk_score > 0.6:
            analysis += "Technical indicators indicate high risk."
        elif risk_score > 0.3:
            analysis += "Technical indicators indicate medium risk."
        else:
            analysis += "Technical indicators indicate low risk."
        
        return {
            "score": round(risk_score, 3),
            "level": risk_level,
            "indicators": {
                "rsi": rsi,
                "trend": trend,
                "volatility": round(volatility, 4) if volatility else None
            },
            "analysis": analysis
        }
    
    def _assess_market_risk(self, market_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Assess market risk
        
        Parameters:
        market_data (dict): Market data
        
        Returns:
        dict: Market risk assessment
        """
        sector = market_data.get("sector", "Unknown")
        market_cap = market_data.get("market_cap", 10000000000)
        
        # Risk based on sector (simplified)
        sector_risk_map = {
            "Technology": 0.6,
            "Healthcare": 0.4,
            "Financial": 0.5,
            "Energy": 0.7,
            "Consumer Cyclical": 0.5,
            "Consumer Defensive": 0.3,
            "Unknown": 0.5
        }
        sector_risk = sector_risk_map.get(sector, 0.5)
        
        # Risk based on market cap (0-1 scale)
        # Smaller companies = higher risk
        if market_cap > 200000000000:  # $200B+
            market_cap_risk = 0.2  # Large cap
        elif market_cap > 10000000000:  # $10B-$200B
            market_cap_risk = 0.5  # Mid cap
        else:
            market_cap_risk = 0.8  # Small cap
        
        # Combined market risk score
        risk_score = (sector_risk + market_cap_risk) / 2
        
        # Determine risk level
        if risk_score > 0.6:
            risk_level = "high"
        elif risk_score > 0.3:
            risk_level = "medium"
        else:
            risk_level = "low"
        
        analysis = f"Sector: {sector}, Market Cap: ${market_cap:,}. "
        if risk_score > 0.6:
            analysis += "Market characteristics indicate high risk."
        elif risk_score > 0.3:
            analysis += "Market characteristics indicate medium risk."
        else:
            analysis += "Market characteristics indicate low risk."
        
        return {
            "score": round(risk_score, 3),
            "level": risk_level,
            "factors": {
                "sector": sector,
                "market_cap": market_cap
            },
            "analysis": analysis
        }
    
    def _calculate_risk_score(self, volatility_risk: Dict[str, Any], 
                            financial_risk: Dict[str, Any],
                            technical_risk: Dict[str, Any],
                            market_risk: Dict[str, Any]) -> float:
        """
        Calculate overall risk score
        
        Parameters:
        volatility_risk (dict): Volatility risk assessment
        financial_risk (dict): Financial risk assessment
        technical_risk (dict): Technical risk assessment
        market_risk (dict): Market risk assessment
        
        Returns:
        float: Overall risk score (0-1)
        """
        # Weighted average of risk components
        # Volatility: 30%, Financial: 25%, Technical: 25%, Market: 20%
        score = (
            volatility_risk["score"] * 0.3 +
            financial_risk["score"] * 0.25 +
            technical_risk["score"] * 0.25 +
            market_risk["score"] * 0.2
        )
        return score
    
    def _determine_risk_level(self, risk_score: float) -> str:
        """
        Determine overall risk level
        
        Parameters:
        risk_score (float): Risk score (0-1)
        
        Returns:
        str: Risk level
        """
        if risk_score > 0.7:
            return "high"
        elif risk_score > 0.4:
            return "medium"
        else:
            return "low"
    
    def _generate_risk_recommendations(self, risk_level: str,
                                    volatility_risk: Dict[str, Any],
                                    financial_risk: Dict[str, Any],
                                    technical_risk: Dict[str, Any],
                                    market_risk: Dict[str, Any]) -> List[str]:
        """
        Generate risk recommendations
        
        Parameters:
        risk_level (str): Overall risk level
        volatility_risk (dict): Volatility risk assessment
        financial_risk (dict): Financial risk assessment
        technical_risk (dict): Technical risk assessment
        market_risk (dict): Market risk assessment
        
        Returns:
        list: Risk recommendations
        """
        recommendations = []
        
        # General recommendation based on risk level
        if risk_level == "high":
            recommendations.append("High overall risk detected. Consider reducing position size or implementing protective stops.")
        elif risk_level == "medium":
            recommendations.append("Medium risk level. Monitor position and consider risk management strategies.")
        else:
            recommendations.append("Low risk level. Position may be suitable for long-term holding.")
        
        # Specific recommendations based on risk components
        if volatility_risk["level"] == "high":
            recommendations.append("High price volatility. Consider using options strategies for risk mitigation.")
        
        if financial_risk["level"] == "high":
            recommendations.append("High financial risk. Monitor earnings reports and financial health indicators.")
        
        if technical_risk["level"] == "high":
            recommendations.append("High technical risk. Watch for key support/resistance levels and trend changes.")
        
        if market_risk["level"] == "high":
            recommendations.append("High market risk. Consider diversification to reduce sector or size exposure.")
        
        # If no specific high risks, add a positive note
        if not any(risk["level"] == "high" for risk in [volatility_risk, financial_risk, technical_risk, market_risk]):
            recommendations.append("No extreme risk factors detected. Overall risk profile appears manageable.")
        
        return recommendations