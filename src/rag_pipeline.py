"""
RAG (Retrieval-Augmented Generation) Pipeline Module
Handles document loading, chunking, embedding, and retrieval
"""

import os
from pathlib import Path
from typing import List, Dict, Any
from langchain_community.vectorstores import FAISS
import yaml

# Updated imports for LangChain 0.3+
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface.embeddings import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document


class RAGPipeline:
    """RAG pipeline for knowledge base retrieval"""
    
    def __init__(self, config_path: str = "configs/config.yaml"):
        """
        Initialize RAG pipeline
        Args:
            config_path: Path to configuration file
        """
        self.config = self._load_config(config_path)
        self.vectorstore = None
        self.embeddings = None
        self.text_splitter = None
        self._initialize_components()
    
    def _load_config(self, config_path: str) -> Dict:
        """Load configuration from YAML file"""
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)
    
    def _initialize_components(self):
        """Initialize embeddings and text splitter"""
        # Initialize embedding model
        embedding_model = self.config['rag']['embedding_model']
        self.embeddings = HuggingFaceEmbeddings(
            model_name=embedding_model
        )
        
        # Initialize text splitter
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.config['rag']['chunk_size'],
            chunk_overlap=self.config['rag']['chunk_overlap'],
            length_function=len,
        )
    
    def load_documents(self, data_dir: str = "data") -> List[Document]:
        """
        Load documents from data directory
        Supports: PDF, TXT, MD, DOCX
        Args:
            data_dir: Directory containing documents
        Returns:
            List of loaded documents
        """
        documents = []
        data_path = Path(data_dir)
        
        if not data_path.exists():
            print(f"Data directory not found: {data_dir}")
            return documents
        
        # Process each file type
        for file_path in data_path.rglob("*"):
            if file_path.is_file():
                try:
                    if file_path.suffix.lower() == '.pdf':
                        loader = PyPDFLoader(str(file_path))
                        docs = loader.load()
                        # Add source metadata
                        for doc in docs:
                            doc.metadata['source'] = str(file_path.name)
                            doc.metadata['file_type'] = 'pdf'
                        documents.extend(docs)
                        
                    elif file_path.suffix.lower() == '.md':
                        from langchain_community.document_loaders import UnstructuredMarkdownLoader
                        loader = UnstructuredMarkdownLoader(str(file_path))
                        docs = loader.load()
                        for doc in docs:
                            doc.metadata['source'] = str(file_path.name)
                            doc.metadata['file_type'] = 'markdown'
                        documents.extend(docs)
                        
                    elif file_path.suffix.lower() == '.txt':
                        from langchain_community.document_loaders import TextLoader
                        loader = TextLoader(str(file_path))
                        docs = loader.load()
                        for doc in docs:
                            doc.metadata['source'] = str(file_path.name)
                            doc.metadata['file_type'] = 'txt'
                        documents.extend(docs)
                        
                    elif file_path.suffix.lower() == '.docx':
                        from langchain_community.document_loaders import UnstructuredWordDocumentLoader
                        loader = UnstructuredWordDocumentLoader(str(file_path))
                        docs = loader.load()
                        for doc in docs:
                            doc.metadata['source'] = str(file_path.name)
                            doc.metadata['file_type'] = 'docx'
                        documents.extend(docs)
                        
                except Exception as e:
                    print(f"Error loading {file_path}: {e}")
        
        print(f"Loaded {len(documents)} documents")
        return documents
    
    def chunk_documents(self, documents: List[Document]) -> List[Document]:
        """
        Chunk documents into smaller pieces
        Args:
            documents: List of documents to chunk
        Returns:
            List of chunked documents
        """
        chunks = self.text_splitter.split_documents(documents)
        
        # Add chunk metadata
        for i, chunk in enumerate(chunks):
            chunk.metadata['chunk_id'] = i
            chunk.metadata['chunk_size'] = len(chunk.page_content)
        
        print(f"Created {len(chunks)} chunks")
        return chunks
    
    def create_embeddings(self, chunks: List[Document]) -> None:
        """
        Create embeddings and store in vector database
        Args:
            chunks: List of chunked documents
        """
        vector_db_type = self.config['rag']['vector_db']
        vector_db_path = self.config['rag']['vector_db_path']
        
        if vector_db_type == 'chromadb':
         self.vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=self.embeddings,
            collection_name="support_kb",
            persist_directory=vector_db_path,
        )
        elif vector_db_type == 'faiss':
            self.vectorstore = FAISS.from_documents(
            documents=chunks,
            embedding=self.embeddings,
        )
        else:
            raise ValueError(f"Unsupported vector_db type: {vector_db_type}")
        
        print(f"Created embeddings in {vector_db_type}")
    
    def build_knowledge_base(self, data_dir: str = "data") -> None:
        """
        Build complete knowledge base from documents
        Args:
            data_dir: Directory containing documents
        """
        print("Building knowledge base...")
        
        # Load documents
        documents = self.load_documents(data_dir)
        if not documents:
            print("No documents found to process")
            return
        
        # Chunk documents
        chunks = self.chunk_documents(documents)
        
        # Create embeddings
        self.create_embeddings(chunks)
        
        print(f"Knowledge base built successfully with {len(chunks)} chunks")
    
    def retrieve(self, query: str, top_k: int = None) -> List[Dict[str, Any]]:
        """
        Retrieve relevant chunks from knowledge base
        Args:
            query: User query
            top_k: Number of chunks to retrieve (default: config value)
        Returns:
            List of retrieved chunks with metadata
        """
        if not self.vectorstore:
            print("Vector store not initialized. Building knowledge base...")
            self.build_knowledge_base()
        
        if top_k is None:
            top_k = self.config['rag']['top_k_retrieval']
        
        # Retrieve similar documents
        retrieved_docs = self.vectorstore.similarity_search(query, k=top_k)
        
        # Calculate confidence scores
        results = []
        for doc in retrieved_docs:
            result = {
                'content': doc.page_content,
                'source': doc.metadata.get('source', 'Unknown'),
                'file_type': doc.metadata.get('file_type', 'unknown'),
                'chunk_id': doc.metadata.get('chunk_id', 0),
                'chunk_size': doc.metadata.get('chunk_size', 0)
            }
            results.append(result)
        
        print(f"Retrieved {len(results)} relevant chunks")
        return results
    
    def get_retrieval_confidence(self, query: str, top_k: int = 1) -> float:
        """
        Get confidence score for retrieval
        Args:
            query: User query
            top_k: Number of chunks to check
        Returns:
            Confidence score (0-1)
        """
        if not self.vectorstore:
            return 0.0
        
        # Get similar documents with scores
        try:
            results = self.vectorstore.similarity_search_with_score(query, k=top_k)
            if not results:
                return 0.0
            
            # Convert score to confidence (lower score = higher confidence)
            best_score = results[0][1]
            confidence = max(0.0, min(1.0, 1.0 - best_score))
            if confidence < 0.1 and best_score < 2.0:
                confidence = 0.2
            
            return confidence
        except Exception as e:
            print(f"Error calculating confidence: {e}")
            return 0.0
    
    def add_documents(self, files: List, data_dir: str = "data") -> bool:
        """
        Add new documents to knowledge base (for UI upload)
        Args:
            files: List of uploaded files
            data_dir: Directory to save files
        Returns:
            True if successful
        """
        try:
            # Save uploaded files
            saved_files = []
            for file in files:
                file_path = Path(data_dir) / file.name
                with open(file_path, 'wb') as f:
                    f.write(file.getvalue())
                saved_files.append(str(file_path))
                print(f"Saved: {file.name}")
            
            # Rebuild knowledge base
            self.build_knowledge_base(data_dir)
            return True
            
        except Exception as e:
            print(f"Error adding documents: {e}")
            return False