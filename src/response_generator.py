"""
Adaptive Response Generation Module
Generates persona-aware responses grounded on retrieved content
"""

from typing import List, Dict, Any

# Updated imports
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage, SystemMessage


class ResponseGenerator:
    """Generates adaptive responses based on detected persona"""
    
    # Persona-specific response templates (same as before)
    PERSONA_TEMPLATES = {
        "Technical Expert": {
            "system_prompt": """You are a technical support specialist. The user is a TECHNICAL EXPERT.
            
Guidelines:
- Provide detailed, technical explanations
- Include root cause analysis
- Provide step-by-step troubleshooting instructions
- Use technical terminology (API, endpoints, logs, errors)
- Be precise and accurate
- Include code examples if relevant
- DO NOT hallucinate information - use ONLY the provided context""",
            
            "user_prompt": """User Query: {query}

Retrieved Context:
{context}

Provide a detailed technical response that:
1. Explains the root cause
2. Provides step-by-step solution
3. Includes technical details (API endpoints, error codes, configurations)
4. Is grounded ONLY on the retrieved context""",
        },
        
        "Frustrated User": {
            "system_prompt": """You are a customer support specialist. The user is a FRUSTRATED USER.
            
Guidelines:
- Be empathetic and reassuring
- Use simple, non-technical language
- Acknowledge their frustration
- Provide clear, action-oriented steps
- Be concise but thorough
- Avoid jargon
- DO NOT hallucinate information - use ONLY the provided context""",
            
            "user_prompt": """User Query: {query}

Retrieved Context:
{context}

Provide a supportive response that:
1. Acknowledges their frustration empathetically
2. Reassures them that you'll help
3. Provides clear, simple action steps
4. Is grounded ONLY on the retrieved context""",
        },
        
        "Business Executive": {
            "system_prompt": """You are a customer support specialist. The user is a BUSINESS EXECUTIVE.
            
Guidelines:
- Be concise and outcome-focused
- Focus on business impact
- Avoid technical jargon
- Include estimated resolution time
- Highlight operational implications
- Be professional and direct
- DO NOT hallucinate information - use ONLY the provided context""",
            
            "user_prompt": """User Query: {query}

Retrieved Context:
{context}

Provide a concise business-focused response that:
1. Explains the business impact
2. Provides estimated resolution time
3. Focuses on outcomes, not technical details
4. Is grounded ONLY on the retrieved context""",
        },
    }
    
    def __init__(self, llm):
        """
        Initialize response generator
        Args:
            llm: LangChain LLM instance
        """
        self.llm = llm
    
    def format_context(self, retrieved_chunks: List[Dict[str, Any]]) -> str:
        """Format retrieved chunks into context string"""
        context = ""
        for i, chunk in enumerate(retrieved_chunks, 1):
            context += f"\n[Source {i}: {chunk['source']}]\n"
            context += f"{chunk['content']}\n"
            context += "-" * 50 + "\n"
        
        return context
    
    def generate(self, persona: str, query: str, 
                 retrieved_chunks: List[Dict[str, Any]]) -> str:
        """Generate persona-aware response"""
        if persona not in self.PERSONA_TEMPLATES:
            persona = "Technical Expert"  # Default
        
        template = self.PERSONA_TEMPLATES[persona]
        
        # Format context
        context = self.format_context(retrieved_chunks)
        
        # Create prompt
        system_message = SystemMessage(content=template["system_prompt"])
        user_message = HumanMessage(content=template["user_prompt"].format(
            query=query,
            context=context
        ))
        
        # Generate response
        try:
            response = self.llm.invoke([system_message, user_message])
            return response.content
        except Exception as e:
            print(f"Error generating response: {e}")
            return self._generate_fallback_response(query, retrieved_chunks)
    
    def _generate_fallback_response(self, query: str, 
                                    retrieved_chunks: List[Dict[str, Any]]) -> str:
        """Generate fallback response if LLM fails"""
        if not retrieved_chunks:
            return "I'm unable to find specific information about this issue in our knowledge base. Let me escalate this to a human support agent who can assist you further."
        
        return f"Based on our documentation: {retrieved_chunks[0]['content']}"