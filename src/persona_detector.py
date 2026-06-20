"""
Persona Detection Module
Classifies users into: Technical Expert, Frustrated User, Business Executive
"""

import re
from typing import Tuple

# Updated imports for LangChain 0.3+
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage


class PersonaDetector:
    """Detects customer persona from incoming messages"""
    
    PERSONAS = {
        "TECHNICAL_EXPERT": "Technical Expert",
        "FRUSTRATED_USER": "Frustrated User",
        "BUSINESS_EXECUTIVE": "Business Executive"
    }
    
    TECHNICAL_KEYWORDS = [
        r'api', r'endpoint', r'authentication', r'error(code)?', r'log(s)?',
        r'database', r'server', r'configuration', r'config', r'debug',
        r'troubleshoot', r'root cause', r'exception', r'stack trace',
        r'http', r'rest', r'json', r'token', r'credential(s)?'
    ]
    
    FRUSTRATED_KEYWORDS = [
        r'nothing works', r'always fails', r'tried everything',
        r'waste of time', r'angry', r'furious', r'terrible',
        r'unacceptable', r'worst', r'hopeless', r'urgent',
        r'immediately', r'right now', r'again', r'still not working'
    ]
    
    BUSINESS_KEYWORDS = [
        r'impact', r'operations', r'business', r'revenue', r'cost',
        r'efficiency', r'timeline', r'deadline', r'resolution time',
        r'ROI', r'productivity', r'downtime', r'sla', r'contract'
    ]
    
    def __init__(self, llm=None):
        self.llm = llm
        self._setup_prompt()
    
    def _setup_prompt(self):
        self.prompt = ChatPromptTemplate.from_template(
            """You are a persona classifier. Analyze the user's message and classify into ONE persona:
            
1. Technical Expert - Uses technical terminology (API, logs, errors)
2. Frustrated User - Emotional language, repeated complaints  
3. Business Executive - Focuses on business impact, prefers concise communication

User Message: "{message}"

Output ONLY the persona name."""
        )
    
    def detect_with_rules(self, message: str) -> Tuple[str, dict]:
        message_lower = message.lower()
        
        technical_count = sum(len(re.findall(keyword, message_lower)) for keyword in self.TECHNICAL_KEYWORDS)
        frustrated_count = sum(len(re.findall(keyword, message_lower)) for keyword in self.FRUSTRATED_KEYWORDS)
        business_count = sum(len(re.findall(keyword, message_lower)) for keyword in self.BUSINESS_KEYWORDS)
        
        confidence = {
            "Technical Expert": technical_count,
            "Frustrated User": frustrated_count,
            "Business Executive": business_count
        }
        
        if technical_count == frustrated_count == business_count == 0:
            if any(indicator in message_lower for indicator in ['!', '?', 'please help', 'need help']):
                persona = "Frustrated User"
            else:
                persona = "Business Executive"
        else:
            persona = max(confidence, key=confidence.get)
        
        return persona, confidence
    
    def detect_with_llm(self, message: str) -> Tuple[str, dict]:
        if not self.llm:
            return self.detect_with_rules(message)
        
        try:
            formatted_prompt = self.prompt.format(message=message)
            response = self.llm([HumanMessage(content=formatted_prompt)])
            persona = response.content.strip()
            
            valid_personas = self.PERSONAS.values()
            if persona not in valid_personas:
                return self.detect_with_rules(message)
            
            return persona, {"llm_confidence": 0.9}
            
        except Exception as e:
            print(f"LLM persona detection failed: {e}")
            return self.detect_with_rules(message)
    
    def detect(self, message: str, method: str = "auto") -> Tuple[str, dict]:
        if method == "rule_based":
            return self.detect_with_rules(message)
        elif method == "llm_prompt":
            return self.detect_with_llm(message)
        else:
            if self.llm:
                return self.detect_with_llm(message)
            else:
                return self.detect_with_rules(message)