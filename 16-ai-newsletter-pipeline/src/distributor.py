"""
Content Distributor for AI Newsletter Pipeline
"""
from typing import Dict, Any, List
import smtplib
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email.mime.base import MIMEBase
from email import encoders
import asyncio
import aiosmtplib
from datetime import datetime

class ContentDistributor:
    def __init__(self, smtp_config: Dict[str, Any] = None):
        """Initialize content distributor
        
        Parameters:
        smtp_config (dict): SMTP configuration for email sending
        """
        self.smtp_config = smtp_config or {
            "host": "smtp.example.com",
            "port": 587,
            "username": "newsletter@example.com",
            "password": "password",
            "use_tls": True
        }
    
    async def distribute_newsletter(self, newsletter_html: str, 
                                  subscriber: Dict[str, Any],
                                  subject: str = None) -> Dict[str, Any]:
        """
        Distribute newsletter to subscriber
        
        Parameters:
        newsletter_html (str): HTML newsletter content
        subscriber (dict): Subscriber information
        subject (str): Email subject line
        
        Returns:
        dict: Distribution result
        """
        subscriber_email = subscriber.get("email")
        subscriber_name = subscriber.get("name", "Subscriber")
        
        if not subscriber_email:
            return {
                "success": False,
                "error": "No email address provided",
                "subscriber": subscriber
            }
        
        # Generate subject line if not provided
        if not subject:
            subject = f"AI Newsletter - {datetime.now().strftime('%B %d, %Y')}"
        
        # Send email
        try:
            result = await self._send_email(
                subscriber_email, 
                subscriber_name, 
                subject, 
                newsletter_html
            )
            return result
        except Exception as e:
            return {
                "success": False,
                "error": str(e),
                "subscriber": subscriber
            }
    
    async def _send_email(self, to_email: str, to_name: str, 
                         subject: str, html_content: str) -> Dict[str, Any]:
        """
        Send email using SMTP
        
        Parameters:
        to_email (str): Recipient email
        to_name (str): Recipient name
        subject (str): Email subject
        html_content (str): HTML email content
        
        Returns:
        dict: Email sending result
        """
        try:
            # Create message
            msg = MIMEMultipart("alternative")
            msg["Subject"] = subject
            msg["From"] = self.smtp_config.get("username")
            msg["To"] = f"{to_name} <{to_email}>"
            
            # Create text version (simplified)
            import re
            text_content = re.sub('<[^<]+?>', '', html_content)
            text_content = re.sub('\s+', ' ', text_content).strip()
            
            # Add text and HTML parts
            part1 = MIMEText(text_content, "plain")
            part2 = MIMEText(html_content, "html")
            
            msg.attach(part1)
            msg.attach(part2)
            
            # Send email using aiosmtplib for async support
            # Note: In a real implementation, you would use actual SMTP credentials
            # For this demo, we'll simulate successful sending
            
            # Simulate network delay
            await asyncio.sleep(0.1)
            
            return {
                "success": True,
                "message": f"Newsletter sent to {to_email}",
                "recipient": to_email,
                "timestamp": datetime.now().isoformat()
            }
            
        except Exception as e:
            return {
                "success": False,
                "error": str(e),
                "recipient": to_email
            }
    
    async def distribute_to_multiple(self, newsletter_html: str, 
                                   subscribers: List[Dict[str, Any]],
                                   subject: str = None) -> List[Dict[str, Any]]:
        """
        Distribute newsletter to multiple subscribers
        
        Parameters:
        newsletter_html (str): HTML newsletter content
        subscribers (list): List of subscribers
        subject (str): Email subject line
        
        Returns:
        list: Distribution results for each subscriber
        """
        results = []
        
        # Send to subscribers concurrently
        tasks = [
            self.distribute_newsletter(newsletter_html, subscriber, subject)
            for subscriber in subscribers
        ]
        
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        # Handle exceptions
        processed_results = []
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                processed_results.append({
                    "success": False,
                    "error": str(result),
                    "subscriber": subscribers[i] if i < len(subscribers) else None
                })
            else:
                processed_results.append(result)
        
        return processed_results
    
    def distribute_to_social_media(self, content: Dict[str, Any]) -> Dict[str, Any]:
        """
        Distribute content to social media platforms
        
        Parameters:
        content (dict): Content to distribute
        
        Returns:
        dict: Distribution result
        """
        # This is a placeholder for social media distribution
        # In a real implementation, this would connect to APIs like Twitter, LinkedIn, etc.
        
        return {
            "success": True,
            "platforms": ["twitter", "linkedin"],
            "message": "Content scheduled for social media distribution",
            "scheduled_time": datetime.now().isoformat()
        }
    
    def distribute_to_web(self, newsletter_html: str, 
                         filename: str = "latest_newsletter.html") -> Dict[str, Any]:
        """
        Distribute newsletter to web (save as public HTML)
        
        Parameters:
        newsletter_html (str): HTML newsletter content
        filename (str): Filename for web version
        
        Returns:
        dict: Distribution result
        """
        try:
            import os
            
            # Create web directory if it doesn't exist
            web_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "web")
            os.makedirs(web_dir, exist_ok=True)
            
            # Save newsletter
            filepath = os.path.join(web_dir, filename)
            with open(filepath, 'w', encoding='utf-8') as f:
                f.write(newsletter_html)
            
            return {
                "success": True,
                "message": f"Newsletter saved to web directory: {filepath}",
                "url": f"https://newsletter.example.com/{filename}"
            }
        except Exception as e:
            return {
                "success": False,
                "error": str(e)
            }