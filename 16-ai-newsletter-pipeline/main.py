"""Main script for 16-ai-newsletter-pipeline"""

import argparse
import asyncio
import os
import json
from src.content_collector import ContentCollector
from src.content_processor import ContentProcessor
from src.personalization import PersonalizationEngine
from src.newsletter_generator import NewsletterGenerator
from src.distributor import ContentDistributor
from src.analytics import AnalyticsEngine
from src.utils import load_subscribers, save_json, format_newsletter_report

async def main():
    parser = argparse.ArgumentParser(description="AI-Powered Newsletter Pipeline")
    parser.add_argument("--workflow", type=str, default="weekly_newsletter", 
                       help="Newsletter workflow type (default: weekly_newsletter)")
    parser.add_argument("--recipients", type=str, default="data/sample_subscribers.csv", 
                       help="Path to recipients file (default: data/sample_subscribers.csv)")
    parser.add_argument("--output", type=str, default="newsletter_output.json", 
                       help="Output file for results (default: newsletter_output.json)")
    
    args = parser.parse_args()
    
    # Load subscribers
    print(f"Loading subscribers from {args.recipients}...")
    subscribers = load_subscribers(args.recipients)
    print(f"Loaded {len(subscribers)} subscribers")
    
    # Initialize pipeline components
    content_collector = ContentCollector()
    content_processor = ContentProcessor()
    personalization_engine = PersonalizationEngine()
    newsletter_generator = NewsletterGenerator()
    distributor = ContentDistributor()
    analytics = AnalyticsEngine()
    
    # Collect content
    print("Collecting content...")
    categories = ["technology", "ai", "data_science", "python"]
    articles = await content_collector.collect_content(categories, max_articles=30)
    print(f"Collected {len(articles)} articles")
    
    # Process content
    print("Processing content...")
    processed_content = await content_processor.process_content(articles)
    print("Content processed successfully")
    
    # Track content performance metrics
    await analytics.analyze_content_performance(articles)
    
    # Generate newsletters for each subscriber
    print("Generating personalized newsletters...")
    newsletter_results = []
    
    for i, subscriber in enumerate(subscribers):
        print(f"Processing subscriber {i+1}/{len(subscribers)}: {subscriber.get('email', 'N/A')}")
        
        # Personalize content
        personalized_content = await personalization_engine.personalize_content(
            subscriber, processed_content
        )
        
        # Generate newsletter
        template_name = f"{args.workflow}.html"
        newsletter_html = await newsletter_generator.generate_newsletter(
            subscriber, personalized_content, template_name
        )
        
        # Distribute newsletter
        subject = f"Your Personalized AI Newsletter - {subscriber.get('name', 'Subscriber')}"
        distribution_result = await distributor.distribute_newsletter(
            newsletter_html, subscriber, subject
        )
        
        # Save newsletter to file
        newsletter_filename = f"newsletter_{subscriber.get('email', f'subscriber_{i}')}.html"
        saved_path = newsletter_generator.save_newsletter(newsletter_html, newsletter_filename)
        
        # Collect results
        result = {
            "subscriber": subscriber,
            "personalized_content": personalized_content,
            "newsletter_path": saved_path,
            "distribution_result": distribution_result,
            "generated_at": distribution_result.get("timestamp", "")
        }
        newsletter_results.append(result)
    
    # Track distribution metrics
    distribution_results = [result["distribution_result"] for result in newsletter_results]
    distribution_metrics = await analytics.track_distribution(distribution_results)
    
    # Generate analytics report
    analytics_report = await analytics.generate_report()
    
    # Compile final results
    final_results = {
        "workflow": args.workflow,
        "total_subscribers": len(subscribers),
        "content_stats": {
            "total_articles": len(articles),
            "categories": list(processed_content.get("categorized_content", {}).keys())
        },
        "distribution_metrics": distribution_metrics,
        "analytics_report": analytics_report,
        "newsletter_results": newsletter_results,
        "generated_at": analytics_report.get("generated_at", "")
    }
    
    # Save results
    save_json(final_results, args.output)
    print(f"Results saved to {args.output}")
    
    # Save individual newsletters
    for result in newsletter_results:
        subscriber_email = result["subscriber"].get("email", "unknown")
        report_data = {
            "subscriber": result["subscriber"],
            "content_stats": final_results["content_stats"],
            "personalization_metadata": result["personalized_content"].get("personalization_metadata", {}),
            "distribution_result": result["distribution_result"],
            "generated_at": result["generated_at"]
        }
        
        report_text = format_newsletter_report(report_data)
        report_filename = f"report_{subscriber_email.replace('@', '_').replace('.', '_')}.txt"
        report_path = os.path.join("outputs", report_filename)
        
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(report_text)
    
    # Print summary
    print("\n" + "="*50)
    print("NEWSLETTER PIPELINE SUMMARY")
    print("="*50)
    print(f"Workflow: {args.workflow}")
    print(f"Subscribers: {len(subscribers)}")
    print(f"Articles Processed: {len(articles)}")
    print(f"Newsletters Generated: {len(newsletter_results)}")
    print(f"Delivery Success Rate: {distribution_metrics.get('success_rate', 0):.2%}")
    
    # Interactive mode
    print("\n" + "="*50)
    print("INTERACTIVE MODE")
    print("="*50)
    print("Commands: 'report' for analytics, 'test' for test run, 'quit' to exit")
    
    while True:
        command = input("\nEnter command: ").strip().lower()
        
        if command in ['quit', 'exit', '']:
            print("Goodbye!")
            break
        
        elif command == 'report':
            print("\nAnalytics Report:")
            print(f"Delivery Success Rate: {distribution_metrics.get('success_rate', 0):.2%}")
            print(f"Successful Deliveries: {distribution_metrics.get('successful_sends', 0)}")
            print(f"Failed Deliveries: {distribution_metrics.get('failed_sends', 0)}")
            
            insights = analytics_report.get("insights", {}).get("insights", [])
            if insights:
                print("\nKey Insights:")
                for insight in insights:
                    print(f"  • {insight}")
        
        elif command == 'test':
            print("\nRunning test workflow...")
            # Run a simplified test
            test_subscriber = {
                "email": "test@example.com",
                "name": "Test User",
                "preferences": "ai,technology"
            }
            
            # Personalize content for test subscriber
            test_personalized = await personalization_engine.personalize_content(
                test_subscriber, processed_content
            )
            
            # Generate test newsletter
            test_newsletter = await newsletter_generator.generate_newsletter(
                test_subscriber, test_personalized, f"{args.workflow}.html"
            )
            
            # Save test newsletter
            test_path = newsletter_generator.save_newsletter(test_newsletter, "test_newsletter.html")
            print(f"Test newsletter saved to {test_path}")

if __name__ == "__main__":
    asyncio.run(main())