"""
Escalation Logic Module
Determines when to escalate to human support
"""

from typing import List, Dict, Any
import yaml


class EscalationManager:
    """Manages escalation logic and triggers"""
    
    def __init__(self, config_path: str = "configs/config.yaml"):
        """
        Initialize escalation manager
        Args:
            config_path: Path to configuration file
        """
        self.config = self._load_config(config_path)
        self.escalation_config = self.config['escalation']
    
    def _load_config(self, config_path: str) -> Dict:
        """Load configuration from YAML file"""
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)
    
    def should_escalate(self, 
                       query: str,
                       retrieved_chunks: List[Dict[str, Any]],
                       retrieval_confidence: float,
                       persona: str,
                       conversation_history: List[Dict[str, str]],
                       unsatisfied_count: int = 0) -> bool:
        """
        Determine if conversation should be escalated
        Args:
            query: Current user query
            retrieved_chunks: Retrieved knowledge base chunks
            retrieval_confidence: Confidence score from retrieval
            persona: Detected persona
            conversation_history: List of previous messages
            unsatisfied_count: Number of times user expressed dissatisfaction
        Returns:
            True if should escalate
        """
        # Check 1: No relevant information found
        if not retrieved_chunks:
            print("Escalation trigger: No relevant information found")
            return True
        
        # Check 2: Low retrieval confidence
        confidence_threshold = self.escalation_config['confidence_threshold']
        if retrieval_confidence < confidence_threshold:
            print(f"Escalation trigger: Low confidence ({retrieval_confidence} < {confidence_threshold})")
            return True
        
        # Check 3: User remains unsatisfied
        unsatisfied_threshold = self.escalation_config['unsatisfied_count_threshold']
        if unsatisfied_count >= unsatisfied_threshold:
            print(f"Escalation trigger: User unsatisfied ({unsatisfied_count} times)")
            return True
        
        # Check 4: Sensitive topics detected
        if self._detect_sensitive_topics(query):
            print("Escalation trigger: Sensitive topic detected")
            return True
        
        # Check 5: Issue cannot be resolved (multiple failed attempts)
        if len(conversation_history) >= 5 and unsatisfied_count >= 2:
            print("Escalation trigger: Multiple failed attempts")
            return True
        
        return False
    
    def _detect_sensitive_topics(self, query: str) -> bool:
        """
        Detect sensitive topics in query
        Args:
            query: User query
        Returns:
            True if sensitive topic detected
        """
        query_lower = query.lower()
        sensitive_topics = self.escalation_config['sensitive_topics']
        
        for topic in sensitive_topics:
            if topic.lower() in query_lower:
                return True
        
        return False
    
    def get_escalation_reason(self,
                             query: str,
                             retrieved_chunks: List[Dict[str, Any]],
                             retrieval_confidence: float,
                             persona: str,
                             unsatisfied_count: int) -> str:
        """
        Get specific reason for escalation
        Args:
            query: Current query
            retrieved_chunks: Retrieved chunks
            retrieval_confidence: Confidence score
            persona: Detected persona
            unsatisfied_count: Unsatisfied count
        Returns:
            Escalation reason string
        """
        if not retrieved_chunks:
            return "No relevant information found in knowledge base"
        
        if retrieval_confidence < self.escalation_config['confidence_threshold']:
            return f"Low retrieval confidence ({retrieval_confidence:.2f})"
        
        if unsatisfied_count >= self.escalation_config['unsatisfied_count_threshold']:
            return f"User expressed dissatisfaction {unsatisfied_count} times"
        
        if self._detect_sensitive_topics(query):
            return "Sensitive topic (billing/legal/account-related)"
        
        return "Issue cannot be resolved with available documentation"


# Test the escalation manager
if __name__ == "__main__":
    manager = EscalationManager()
    
    # Test cases
    test_queries = [
        "How do I reset my password?",  # Sensitive
        "My API is returning 401 error",  # Technical
        "This is terrible! Nothing works!",  # Frustrated
    ]
    
    for query in test_queries:
        is_sensitive = manager._detect_sensitive_topics(query)
        print(f"Query: {query}")
        print(f"Sensitive: {is_sensitive}\n")