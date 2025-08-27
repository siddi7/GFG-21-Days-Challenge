"""
Newsletter Generator for AI Newsletter Pipeline
"""
from typing import Dict, Any, List
from jinja2 import Environment, FileSystemLoader
import os
from datetime import datetime

class NewsletterGenerator:
    def __init__(self, templates_dir: str = "templates"):
        """Initialize newsletter generator
        
        Parameters:
        templates_dir (str): Directory containing newsletter templates
        """
        self.templates_dir = templates_dir
        self.env = Environment(loader=FileSystemLoader(templates_dir))
    
    async def generate_newsletter(self, subscriber: Dict[str, Any], 
                                personalized_content: Dict[str, Any], 
                                template_name: str = "weekly_newsletter.html") -> str:
        """
        Generate personalized newsletter for a subscriber
        
        Parameters:
        subscriber (dict): Subscriber information
        personalized_content (dict): Personalized content
        template_name (str): Template to use for newsletter
        
        Returns:
        str: Generated newsletter HTML
        """
        # Load template
        try:
            template = self.env.get_template(template_name)
        except Exception as e:
            print(f"Error loading template {template_name}: {e}")
            # Fallback to default template content
            return self._generate_fallback_newsletter(subscriber, personalized_content)
        
        # Prepare template data
        template_data = self._prepare_template_data(subscriber, personalized_content)
        
        # Render template
        try:
            newsletter_html = template.render(**template_data)
            return newsletter_html
        except Exception as e:
            print(f"Error rendering template: {e}")
            return self._generate_fallback_newsletter(subscriber, personalized_content)
    
    def _prepare_template_data(self, subscriber: Dict[str, Any], 
                             personalized_content: Dict[str, Any]) -> Dict[str, Any]:
        """
        Prepare data for template rendering
        
        Parameters:
        subscriber (dict): Subscriber information
        personalized_content (dict): Personalized content
        
        Returns:
        dict: Template data
        """
        # Extract subscriber information
        subscriber_name = subscriber.get("name", "Subscriber")
        subscriber_email = subscriber.get("email", "")
        subscriber_preferences = subscriber.get("preferences", "technology")
        
        # Extract personalized content
        content = personalized_content.get("personalized_content", {})
        featured_article = content.get("featured_article")
        categorized_content = content.get("categorized_content", {})
        personalized_recommendations = content.get("personalized_recommendations", [])
        trending_article = content.get("trending_article")
        
        # Generate newsletter metadata
        newsletter_date = datetime.now().strftime("%B %d, %Y")
        newsletter_title = f"AI Newsletter - {newsletter_date}"
        
        # Generate URLs
        base_url = "https://newsletter.example.com"
        unsubscribe_url = f"{base_url}/unsubscribe?email={subscriber_email}"
        preferences_url = f"{base_url}/preferences?email={subscriber_email}"
        
        return {
            "newsletter_title": newsletter_title,
            "newsletter_date": newsletter_date,
            "subscriber_name": subscriber_name,
            "subscriber_email": subscriber_email,
            "subscriber_preferences": subscriber_preferences,
            "subscriber_count": "10,000+",  # Sample data
            "featured_article": featured_article,
            "categorized_content": categorized_content,
            "personalized_recommendations": personalized_recommendations,
            "trending_article": trending_article,
            "unsubscribe_url": unsubscribe_url,
            "preferences_url": preferences_url
        }
    
    def _generate_fallback_newsletter(self, subscriber: Dict[str, Any], 
                                    personalized_content: Dict[str, Any]) -> str:
        """
        Generate fallback newsletter if template rendering fails
        
        Parameters:
        subscriber (dict): Subscriber information
        personalized_content (dict): Personalized content
        
        Returns:
        str: Fallback newsletter HTML
        """
        subscriber_name = subscriber.get("name", "Subscriber")
        subscriber_preferences = subscriber.get("preferences", "technology")
        
        content = personalized_content.get("personalized_content", {})
        featured_article = content.get("featured_article", {})
        categorized_content = content.get("categorized_content", {})
        
        # Simple HTML newsletter
        html = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <title>AI Newsletter</title>
        </head>
        <body>
            <h1>Hello {subscriber_name}!</h1>
            <p>Here's your personalized newsletter based on your interests: {subscriber_preferences}</p>
        """
        
        if featured_article:
            html += f"""
            <h2>Featured Article</h2>
            <h3>{featured_article.get('title', 'Untitled')}</h3>
            <p>{featured_article.get('summary', 'No summary available')}</p>
            <p><a href="{featured_article.get('url', '#')}">Read more</a></p>
            """
        
        if categorized_content:
            html += "<h2>Top Stories</h2>"
            for category, articles in list(categorized_content.items())[:3]:
                html += f"<h3>{category.title()}</h3>"
                for article in articles[:2]:
                    html += f"""
                    <h4>{article.get('title', 'Untitled')}</h4>
                    <p>{article.get('summary', 'No summary available')}</p>
                    <p><a href="{article.get('url', '#')}">Read more</a></p>
                    """
        
        html += """
            <p>Thank you for subscribing!</p>
            <p><a href="https://newsletter.example.com/unsubscribe">Unsubscribe</a></p>
        </body>
        </html>
        """
        
        return html
    
    async def generate_text_version(self, html_newsletter: str) -> str:
        """
        Generate text version of newsletter from HTML
        
        Parameters:
        html_newsletter (str): HTML newsletter
        
        Returns:
        str: Text version of newsletter
        """
        # Simple text extraction (in practice, use html2text or similar library)
        import re
        
        # Remove HTML tags
        text = re.sub('<[^<]+?>', '', html_newsletter)
        
        # Clean up extra whitespace
        text = re.sub('\s+', ' ', text)
        text = text.strip()
        
        return text
    
    def save_newsletter(self, newsletter_html: str, filename: str) -> str:
        """
        Save newsletter to file
        
        Parameters:
        newsletter_html (str): HTML newsletter
        filename (str): Filename to save newsletter
        
        Returns:
        str: Path to saved newsletter
        """
        # Create outputs directory if it doesn't exist
        outputs_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "outputs")
        os.makedirs(outputs_dir, exist_ok=True)
        
        # Save newsletter
        filepath = os.path.join(outputs_dir, filename)
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(newsletter_html)
        
        return filepath