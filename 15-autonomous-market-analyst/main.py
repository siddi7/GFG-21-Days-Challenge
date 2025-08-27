"""Main script for 15-autonomous-market-analyst"""

import argparse
import asyncio
import json
import os
from src.agent_manager import AgentManager
from src.utils import format_report, save_json

async def main():
    parser = argparse.ArgumentParser(description="Autonomous Market Analyst")
    parser.add_argument("--asset", type=str, default="AAPL", 
                       help="Asset symbol to analyze (default: AAPL)")
    parser.add_argument("--period", type=str, default="1y", 
                       help="Analysis period (default: 1y)")
    parser.add_argument("--output", type=str, default="market_analysis.json", 
                       help="Output file for analysis results")
    
    args = parser.parse_args()
    
    # Initialize agent manager
    agent_manager = AgentManager()
    
    # Conduct market analysis
    print(f"Starting market analysis for: {args.asset}")
    print(f"Period: {args.period}")
    
    # Run analysis
    analysis_results = await agent_manager.analyze_market(args.asset, args.period)
    
    # Save results
    save_json(analysis_results, args.output)
    print(f"Analysis results saved to {args.output}")
    
    # Also save as formatted text
    formatted_report = format_report(analysis_results["report"])
    txt_output = args.output.replace(".json", ".txt")
    with open(txt_output, "w", encoding="utf-8") as f:
        f.write(formatted_report)
    print(f"Formatted report saved to {txt_output}")
    
    # Print summary
    print("\nMarket Analysis Summary:")
    print(f"Asset: {analysis_results['asset']}")
    print(f"Current Price: ${analysis_results['technical_analysis'].get('current_price', 0):.2f}")
    print(f"Price Change: {analysis_results['technical_analysis'].get('price_change_percent', 0):+.2f}%")
    print(f"Sentiment Score: {analysis_results['sentiment_analysis'].get('overall_sentiment', 0):.2f}")
    print(f"Risk Level: {analysis_results['risk_assessment'].get('risk_level', 'unknown')}")
    
    # Interactive mode
    print("\n" + "="*50)
    print("INTERACTIVE MODE")
    print("="*50)
    print("Enter asset symbols to analyze or 'quit' to exit")
    
    while True:
        asset_input = input("\nAsset symbol (or 'quit'): ").strip()
        
        if asset_input.lower() in ['quit', 'exit', '']:
            print("Goodbye!")
            break
        
        if not asset_input:
            continue
        
        try:
            print(f"\nAnalyzing {asset_input}...")
            results = await agent_manager.analyze_market(asset_input, args.period)
            
            # Display key metrics
            print(f"\nKey Metrics for {asset_input}:")
            print(f"  Price: ${results['technical_analysis'].get('current_price', 0):.2f}")
            print(f"  Change: {results['technical_analysis'].get('price_change_percent', 0):+.2f}%")
            print(f"  Sentiment: {results['sentiment_analysis'].get('overall_sentiment', 0):.2f}")
            print(f"  Risk: {results['risk_assessment'].get('risk_level', 'unknown')}")
            
            # Save option
            save_option = input("\nSave detailed report? (y/n): ").strip().lower()
            if save_option == 'y':
                filename = f"{asset_input}_analysis.json"
                save_json(results, filename)
                print(f"Report saved to {filename}")
                
        except Exception as e:
            print(f"Error analyzing {asset_input}: {str(e)}")

if __name__ == "__main__":
    asyncio.run(main())