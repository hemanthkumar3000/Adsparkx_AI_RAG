# 🤖 Adsparkx AI - Persona-Adaptive Customer Support Agent

**Persona-Aware Customer Support Agent using LLMs, RAG, and Human Escalation**

An intelligent customer support agent that automatically detects customer personas, retrieves relevant information from a knowledge base, generates adaptive responses in suitable tones, and escalates to human support when necessary.

---

## 🎯 Project Overview

This system classifies users into three personas:
- **Technical Expert**: Wants detailed technical explanations
- **Frustrated User**: Needs empathetic, simple communication  
- **Business Executive**: Prefers concise, impact-focused responses

The agent uses **Retrieval-Augmented Generation (RAG)** to ground responses in actual documentation and includes configurable **escalation logic** for human handoff.

---

## 🛠️ Tech Stack

| Component | Technology | Version |
|-----------|------------|---------|
| **Language** | Python | 3.11+ |
| **UI Framework** | Streamlit | 1.28+ |
| **LLM Framework** | LangChain | 0.0.350+ |
| **LLM Provider** | OpenAI / Google / Ollama | GPT-4o / Gemini / llama3 |
| **Embeddings** | Sentence Transformers | all-MiniLM-L6-v2 |
| **Vector Database** | ChromaDB | 0.4.18+ |
| **Document Processing** | PyPDF, python-docx | Latest |
| **Configuration** | YAML | Latest |

---

## 🏗️ Architecture Diagram
User (Streamlit UI)
        │
        ▼
    main.py  ────────────────────────────────────────────────────────────────
        │
        ├─ PersonaDetector (persona_detector.py)
        │      - Rule-based + optional LLM classifier
        │      - Outputs: persona + confidence scores
        │
        ├─ RAGPipeline (rag_pipeline.py)
        │      - Document loaders (MD, PDF, etc.)
        │      - Text splitter (RecursiveCharacterTextSplitter)
        │      - Embeddings (Sentence Transformers / LangChain embeddings)
        │      - Vector store (ChromaDB)
        │      - Retrieval + retrieval confidence
        │
        ├─ ResponseGenerator (response_generator.py)
        │      - Persona-specific prompts
        │      - Uses LLM (ChatOllama / OpenAI / Google) if available
        │      - Fallback: template-based response grounded on retrieved chunks
        │
        ├─ EscalationManager (escalation.py)
        │      - Checks:
        │          • No / low-quality retrieval
        │          • Sensitive topics (billing, password, legal, etc.)
        │          • Repeated user frustration (unsatisfied_count)
        │      - Decides: respond vs escalate
        │
        └─ HandoffSummary (handoff.py)
               - Builds JSON summary for human agent:
                   • persona
                   • issue
                   • documents_used
                   • attempted_steps
                   • recommendation
                   • conversation_history
                   • escalation_reason
                   • timestamp