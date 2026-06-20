"""
Human Handoff Summary Module
Generates structured summary for human support escalation
"""

from typing import List, Dict, Any
from datetime import datetime


class HandoffSummary:
    """Generates structured handoff summaries for escalation"""
    
    def generate(self,
                persona: str,
                query: str,
                retrieved_chunks: List[Dict[str, Any]],
                conversation_history: List[Dict[str, str]],
                attempted_steps: List[str],
                escalation_reason: str) -> Dict[str, Any]:
        """
        Generate structured handoff summary
        Args:
            persona: Detected persona
            query: Current user query
            retrieved_chunks: Retrieved knowledge base chunks
            conversation_history: List of previous messages
            attempted_steps: Steps already attempted
            escalation_reason: Reason for escalation
        Returns:
            Structured handoff summary dictionary
        """
        # Extract document names
        documents_used = [chunk['source'] for chunk in retrieved_chunks]
        
        # Extract issue summary from query
        issue_summary = self._extract_issue_summary(query)
        
        # Generate recommended next steps
        recommended_steps = self._generate_recommendations(
            persona, issue_summary, attempted_steps
        )
        
        # Build summary
        summary = {
            "persona": persona,
            "issue": issue_summary,
            "documents_used": documents_used,
            "attempted_steps": attempted_steps,
            "recommendation": recommended_steps,
            "conversation_history": conversation_history,
            "escalation_reason": escalation_reason,
            "timestamp": datetime.now().isoformat()
        }
        
        return summary
    
    def _extract_issue_summary(self, query: str) -> str:
        """
        Extract concise issue summary from query
        Args:
            query: User query
        Returns:
            Concise issue summary
        """
        # Simple extraction: use first 100 characters
        return query[:100] if len(query) > 100 else query
    
    def _generate_recommendations(self,
                                 persona: str,
                                 issue: str,
                                 attempted_steps: List[str]) -> str:
        """
        Generate recommended next steps
        Args:
            persona: Detected persona
            issue: Issue summary
            attempted_steps: Steps already attempted
        Returns:
            Recommendation string
        """
        recommendations = []
        
        if persona == "Technical Expert":
            recommendations.extend([
                "Review system logs for error details",
                "Check API configuration and authentication tokens",
                "Verify database connectivity"
            ])
        elif persona == "Frustrated User":
            recommendations.extend([
                "Escalate to senior support agent",
                "Provide immediate workaround if available",
                "Follow up within 24 hours"
            ])
        elif persona == "Business Executive":
            recommendations.extend([
                "Assess business impact and timeline",
                "Provide executive summary",
                "Schedule follow-up meeting"
            ])
        
        # Add generic recommendations
        recommendations.extend([
            "Investigate account/system status",
            "Check for known issues or outages"
        ])
        
        return "; ".join(recommendations[:3])
    
    def to_json(self, summary: Dict[str, Any]) -> str:
        """
        Convert summary to JSON string
        Args:
            summary: Handoff summary dictionary
        Returns:
            JSON string
        """
        import json
        return json.dumps(summary, indent=2)
    
    def to_markdown(self, summary: Dict[str, Any]) -> str:
        """
        Convert summary to markdown format
        Args:
            summary: Handoff summary dictionary
        Returns:
            Markdown string
        """
        markdown = f"""
# Human Handoff Summary

**Timestamp:** {summary['timestamp']}
**Persona:** {summary['persona']}
**Escalation Reason:** {summary['escalation_reason']}

## Issue
{summary['issue']}

## Documents Used
{', '.join(summary['documents_used'])}

## Attempted Steps
{', '.join(summary['attempted_steps'])}

## Recommended Next Steps
{summary['recommendation']}

## Conversation History
"""
        for msg in summary['conversation_history']:
            if 'user' in msg:
                markdown += f"\n- **User:** {msg['user']}\n"
            if 'assistant' in msg:
                markdown += f"- **Agent:** {msg['assistant']}\n"
        
        return markdown


# Test the handoff summary
if __name__ == "__main__":
    handoff = HandoffSummary()
    
    summary = handoff.generate(
        persona="Frustrated User",
        query="I can't reset my password and nothing works!",
        retrieved_chunks=[
            {'source': 'password_reset_guide.pdf'},
            {'source': 'account_issues.md'}
        ],
        conversation_history=[
            {'user': "I can't reset my password"},
            {'assistant': "Try clicking 'Reset Password'"},
            {'user': "I already tried that, it still doesn't work!"}
        ],
        attempted_steps=["Password reset", "Browser cache clear"],
        escalation_reason="User unsatisfied after multiple attempts"
    )
    
    print(handoff.to_json(summary))