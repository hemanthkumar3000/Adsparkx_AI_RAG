"""
Main Streamlit UI Application
Persona-Adaptive Customer Support Agent with Document Upload
"""

import streamlit as st
import os
import yaml
from datetime import datetime
from typing import List, Dict, Any

# Import custom modules (from same directory)

from persona_detector import PersonaDetector
from rag_pipeline import RAGPipeline
from response_generator import ResponseGenerator
from escalation import EscalationManager
from handoff import HandoffSummary

# Try to import LLM (fallback handling)
try:
    from langchain_openai import ChatOpenAI
    from langchain_google_genai import ChatGoogleGenerativeAI
    from langchain_ollama import ChatOllama
    HAS_LLM = True
except ImportError:
    HAS_LLM = False


# Page configuration
st.set_page_config(
    page_title="Adsparkx AI - Persona Support Agent",
    page_icon="🤖",
    layout="wide",
)


def initialize_components():
    """Initialize all components"""
    if 'rag_pipeline' not in st.session_state:
        st.session_state.rag_pipeline = RAGPipeline()
    
    if 'persona_detector' not in st.session_state:
        st.session_state.persona_detector = PersonaDetector()
    
    if 'escalation_manager' not in st.session_state:
        st.session_state.escalation_manager = EscalationManager()
    
    if 'handoff' not in st.session_state:
        st.session_state.handoff = HandoffSummary()
    
    if 'llm' not in st.session_state:
        st.session_state.llm = initialize_llm()
    
    if 'response_generator' not in st.session_state:
        st.session_state.response_generator = ResponseGenerator(st.session_state.llm)
    
    if 'conversation_history' not in st.session_state:
        st.session_state.conversation_history = []
    
    if 'unsatisfied_count' not in st.session_state:
        st.session_state.unsatisfied_count = 0


def initialize_llm():
    """Initialize LLM based on configuration"""
    if not HAS_LLM:
        return None
    
    try:
        with open('configs/config.yaml', 'r') as f:
            config = yaml.safe_load(f)
        
        provider = config['response']['llm_provider']
        model = config['response']['llm_model']
        
        if provider == 'openai':
            return ChatOpenAI(model=model, temperature=0.7)
        elif provider == 'google':
            return ChatGoogleGenerativeAI(model=model, temperature=0.7)
        elif provider == 'ollama':
            return ChatOllama(model=model)
        else:
            return None
    except Exception as e:
        print(f"Error initializing LLM: {e}")
        return None


def build_knowledge_base():
    """Build knowledge base from data directory"""
    if 'rag_pipeline' not in st.session_state:
        initialize_components()
    
    st.session_state.rag_pipeline.build_knowledge_base("data")


# Initialize components
initialize_components()

# Build knowledge base if not already built
if 'kbBuilt' not in st.session_state:
    with st.spinner("Building knowledge base..."):
        build_knowledge_base()
    st.session_state.kbBuilt = True


# ==================== UI LAYOUT ====================

st.title("🤖 Adsparkx AI - Persona-Adaptive Customer Support Agent")
st.markdown("""
**Intelligent support agent that adapts to customer persona** using LLMs, RAG, and human escalation.
""")

# Create sidebar for upload and settings
with st.sidebar:
    st.header("📁 Upload Documents")
    st.markdown("Upload support documents to enhance the knowledge base")
    
    uploaded_files = st.file_uploader(
        "Choose files (PDF, TXT, MD, DOCX)",
        type=["pdf", "txt", "md", "docx"],
        accept_multiple_files=True
    )
    
    if uploaded_files:
        if st.button("Upload & Build Knowledge Base", type="primary"):
            with st.spinner("Uploading and processing documents..."):
                success = st.session_state.rag_pipeline.add_documents(
                    uploaded_files, "data"
                )
                
                if success:
                    st.success("Documents uploaded and knowledge base rebuilt!")
                    st.session_state.kbBuilt = False
                else:
                    st.error("Failed to upload documents")
    
    st.markdown("---")
    
    st.header("📊 Knowledge Base Stats")
    if st.session_state.rag_pipeline.vectorstore:
        try:
            collection = st.session_state.rag_pipeline.vectorstore.get()
            st.info(f"**Chunks:** {len(collection['ids'])}")
            st.info(f"**Documents:** {len(set(collection['metadatas'][i]['source'] for i in range(len(collection['metadatas']))))}")
        except:
            st.warning("Knowledge base not initialized")
    
    st.markdown("---")
    
    st.header("⚙️ Settings")
    
    # Persona detection method
    persona_method = st.selectbox(
        "Persona Detection Method",
        ["auto", "rule_based", "llm_prompt"]
    )
    
    # Retrieval top-k
    top_k = st.slider("Top-K Retrieval", 1, 10, 5)
    
    # Escalation threshold
    escalation_threshold = st.slider(
        "Escalation Confidence Threshold",
        0.0, 1.0, 0.5, 0.1
    )


# ==================== MAIN CHAT INTERFACE ====================

st.header("💬 Chat with Support Agent")

# Chat container
chat_container = st.container()

with chat_container:
    # Display conversation history
    for msg in st.session_state.conversation_history:
        if 'user' in msg:
            with st.chat_message("user"):
                st.write(msg['user'])
        if 'assistant' in msg:
            with st.chat_message("🤖"):
                st.write(msg['assistant'])
                
                if 'persona' in msg:
                    st.info(f"**Detected Persona:** {msg['persona']}")
                
                if 'sources' in msg and msg['sources']:
                    st.markdown("**Retrieved Sources:**")
                    for source in msg['sources']:
                        st.caption(f"📄 {source}")
                
                if 'escalated' in msg and msg['escalated']:
                    st.error("🚨 **Escalated to Human Support**")
                    # Show last handoff summary if stored
                    if 'last_handoff_summary' in st.session_state and st.session_state.last_handoff_summary:
                        import json
                        safe_summary = json.loads(
                            json.dumps(st.session_state.last_handoff_summary, default=str)
                        )
                        st.json(safe_summary)

    # Chat input
    user_query = st.chat_input("Type your message...")

    if user_query:
        with st.chat_message("user"):
            st.write(user_query)

        with st.spinner("Processing..."):
            # 1. Persona detection, retrieval, etc...
            persona, confidence = st.session_state.persona_detector.detect(
                user_query, method=persona_method
            )
            retrieved_chunks = st.session_state.rag_pipeline.retrieve(
                user_query, top_k=top_k
            )
            retrieval_confidence = st.session_state.rag_pipeline.get_retrieval_confidence(
                user_query, top_k=1
            )

            should_escalate = st.session_state.escalation_manager.should_escalate(
                query=user_query,
                retrieved_chunks=retrieved_chunks,
                retrieval_confidence=retrieval_confidence,
                persona=persona,
                conversation_history=st.session_state.conversation_history,
                unsatisfied_count=st.session_state.unsatisfied_count
            )

            assistant_msg = {}
            handoff_summary = None  # define with default

            if should_escalate:
                escalation_reason = st.session_state.escalation_manager.get_escalation_reason(
                    user_query, retrieved_chunks, retrieval_confidence, persona,
                    st.session_state.unsatisfied_count
    )

                handoff_summary = st.session_state.handoff.generate(
                    persona=persona,
                    query=user_query,
                    retrieved_chunks=retrieved_chunks,
                    conversation_history=st.session_state.conversation_history,
                    attempted_steps=[],
                    escalation_reason=escalation_reason
               )
    
                response = (
                    f"🚨 **This issue has been escalated to human support.**\n\n"
                    f"**Escalation Reason:** {escalation_reason}\n\n"
                    "Your support case has been created with a detailed summary."
                 )

                assistant_msg = {
                    "assistant": response,
                    "persona": persona,
                    "sources": [chunk["source"] for chunk in retrieved_chunks],
                    "escalated": True,
               }
    
                st.session_state.last_handoff_summary = handoff_summary
                

            else:
                response = st.session_state.response_generator.generate(
                    persona=persona,
                    query=user_query,
                    retrieved_chunks=retrieved_chunks,
             )

                if any(indicator in user_query.lower() for indicator in
                      ["not working", "still broken", "failed", "error"]):
                    st.session_state.unsatisfied_count += 1

                assistant_msg = {
                    "assistant": response,
                    "persona": persona,
                    "sources": [chunk["source"] for chunk in retrieved_chunks],
                    "escalated": False,
                }

                # clear any previous summary
                st.session_state.last_handoff_summary = None

            # update conversation history
            st.session_state.conversation_history.append({"user": user_query})
            st.session_state.conversation_history.append(assistant_msg)
        
        # Display assistant response
    with st.chat_message("🤖"):
         st.write(response)
    
    with st.expander("📊 Processing Details"):
        st.info(f"**Detected Persona:** {persona}")
        st.info(f"**Persona Confidence:** {confidence}")
        st.info(f"**Retrieval Confidence:** {retrieval_confidence:.2f}")
        
        if retrieved_chunks:
            st.markdown("**Retrieved Sources:**")
            for i, chunk in enumerate(retrieved_chunks, 1):
                st.caption(f"{i}. 📄 {chunk['source']} ({chunk['chunk_size']} chars)")
        
        if should_escalate:
            st.error("🚨 **Escalated to Human Support**")
            if handoff_summary is not None:
                import json
                safe_summary = json.loads(json.dumps(handoff_summary, default=str))
                st.json(safe_summary)  # handoff_summary defined in this scope


# ==================== FOOTER ====================

st.markdown("---")
st.markdown("""
<div style='text-align: center; color: gray;'>
  <strong>Adsparkx AI Assignment</strong> | Persona-Adaptive Customer Support Agent<br>
  Built with LangChain, RAG, Streamlit | Tech Stack: Python 3.11+, LLMs, Vector DB
</div>
""", unsafe_allow_html=True)