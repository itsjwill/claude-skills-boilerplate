#!/usr/bin/env python3
"""
RAG (Retrieval-Augmented Generation) Example

This module demonstrates a complete RAG implementation using the claude-skills toolkit.
It shows how to:
- Load and process documents
- Create embeddings and vector store
- Perform similarity search
- Generate responses using retrieved context

Usage:
    python examples/rag_example.py
"""

import asyncio
import logging
import sys
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
import json

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.llm_client import LLMClient
from src.embeddings import EmbeddingService
from src.chains import Chain, ChainStep

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class DocumentProcessor:
    """Handles document loading and text processing."""
    
    def __init__(self, chunk_size: int = 1000, overlap: int = 200):
        """
        Initialize document processor.
        
        Args:
            chunk_size: Size of text chunks for processing
            overlap: Overlap between consecutive chunks
        """
        self.chunk_size = chunk_size
        self.overlap = overlap
    
    def load_text_file(self, file_path: Path) -> str:
        """
        Load text from a file.
        
        Args:
            file_path: Path to the text file
            
        Returns:
            File content as string
            
        Raises:
            FileNotFoundError: If file doesn't exist
            UnicodeDecodeError: If file encoding is not supported
        """
        try:
            return file_path.read_text(encoding='utf-8')
        except UnicodeDecodeError:
            logger.warning(f"UTF-8 decode failed for {file_path}, trying latin-1")
            return file_path.read_text(encoding='latin-1')
    
    def chunk_text(self, text: str) -> List[str]:
        """
        Split text into overlapping chunks.
        
        Args:
            text: Input text to chunk
            
        Returns:
            List of text chunks
        """
        if len(text) <= self.chunk_size:
            return [text]
        
        chunks = []
        start = 0
        
        while start < len(text):
            end = start + self.chunk_size
            
            # Try to break at sentence boundaries
            if end < len(text):
                # Look for sentence endings within the last 100 characters
                sentence_end = text.rfind('.', end - 100, end)
                if sentence_end > start:
                    end = sentence_end + 1
            
            chunks.append(text[start:end].strip())
            
            if end >= len(text):
                break
                
            start = end - self.overlap
        
        return chunks
    
    def process_documents(self, documents: Dict[str, str]) -> List[Dict[str, Any]]:
        """
        Process documents into chunks with metadata.
        
        Args:
            documents: Dictionary mapping document names to content
            
        Returns:
            List of document chunks with metadata
        """
        processed_docs = []
        
        for doc_name, content in documents.items():
            chunks = self.chunk_text(content)
            
            for i, chunk in enumerate(chunks):
                processed_docs.append({
                    'content': chunk,
                    'metadata': {
                        'source': doc_name,
                        'chunk_id': i,
                        'total_chunks': len(chunks)
                    }
                })
        
        return processed_docs


class RAGSystem:
    """Complete RAG (Retrieval-Augmented Generation) system."""
    
    def __init__(
        self,
        llm_client: LLMClient,
        embedding_service: EmbeddingService,
        top_k: int = 5
    ):
        """
        Initialize RAG system.
        
        Args:
            llm_client: LLM client for generation
            embedding_service: Service for creating and searching embeddings
            top_k: Number of top documents to retrieve
        """
        self.llm_client = llm_client
        self.embedding_service = embedding_service
        self.top_k = top_k
        self.documents: List[Dict[str, Any]] = []
        self.doc_processor = DocumentProcessor()
        
        # Initialize chain for RAG processing
        self.rag_chain = Chain("RAG Processing Chain")
        self._setup_chain()
    
    def _setup_chain(self) -> None:
        """Setup the RAG processing chain."""
        
        async def retrieve_step(context: Dict[str, Any]) -> Dict[str, Any]:
            """Retrieve relevant documents."""
            query = context['query']
            retrieved_docs = await self.retrieve_documents(query)
            context['retrieved_docs'] = retrieved_docs
            return context
        
        async def generate_step(context: Dict[str, Any]) -> Dict[str, Any]:
            """Generate response using retrieved context."""
            query = context['query']
            docs = context['retrieved_docs']
            response = await self.generate_response(query, docs)
            context['response'] = response
            return context
        
        self.rag_chain.add_step(ChainStep("retrieve", retrieve_step))
        self.rag_chain.add_step(ChainStep("generate", generate_step))
    
    async def add_documents(self, documents: Dict[str, str]) -> None:
        """
        Add documents to the RAG system.
        
        Args:
            documents: Dictionary mapping document names to content
        """
        logger.info(f"Processing {len(documents)} documents...")
        
        # Process documents into chunks
        processed_docs = self.doc_processor.process_documents(documents)
        
        # Create embeddings for all chunks
        texts = [doc['content'] for doc in processed_docs]
        
        logger.info(f"Creating embeddings for {len(texts)} text chunks...")
        await self.embedding_service.add_texts(texts)
        
        # Store document metadata
        self.documents.extend(processed_docs)
        
        logger.info(f"Added {len(processed_docs)} document chunks to RAG system")
    
    async def retrieve_documents(self, query: str) -> List[Dict[str, Any]]:
        """
        Retrieve relevant documents for a query.
        
        Args:
            query: Search query
            
        Returns:
            List of relevant documents with scores
        """
        try:
            # Search for similar documents
            results = await self.embedding_service.similarity_search(
                query, 
                top_k=self.top_k
            )
            
            retrieved_docs = []
            for result in results:
                idx = result['index']
                if idx < len(self.documents):
                    doc = self.documents[idx].copy()
                    doc['similarity_score'] = result['score']
                    retrieved_docs.append(doc)
            
            logger.info(f"Retrieved {len(retrieved_docs)} documents for query: {query[:50]}...")
            return retrieved_docs
            
        except Exception as e:
            logger.error(f"Error retrieving documents: {e}")
            return []
    
    async def generate_response(
        self, 
        query: str, 
        retrieved_docs: List[Dict[str, Any]]
    ) -> str:
        """
        Generate response using retrieved documents as context.
        
        Args:
            query: User query
            retrieved_docs: List of retrieved documents
            
        Returns:
            Generated response
        """
        if not retrieved_docs:
            return "I don't have enough information to answer your question."
        
        # Prepare context from retrieved documents
        context_parts = []
        for i, doc in enumerate(retrieved_docs):
            source = doc['metadata']['source']
            content = doc['content']
            score = doc.get('similarity_score', 0)
            
            context_parts.append(
                f"Source {i+1} ({source}, relevance: {score:.3f}):\n{content}"
            )
        
        context = "\n\n".join(context_parts)
        
        # Create prompt for LLM
        prompt = f"""Based on the following context, please answer the user's question. If the context doesn't contain enough information to answer the question, say so clearly.

Context:
{context}

Question: {query}

Answer:"""
        
        try:
            response = await self.llm_client.generate_response(prompt)
            return response
            
        except Exception as e:
            logger.error(f"Error generating response: {e}")
            return "I encountered an error while generating the response. Please try again."
    
    async def query(self, question: str) -> Dict[str, Any]:
        """
        Process a query through the complete RAG pipeline.
        
        Args:
            question: User question
            
        Returns:
            Dictionary containing query results and metadata
        """
        logger.info(f"Processing query: {question[:100]}...")
        
        try:
            # Run the RAG chain
            result = await self.rag_chain.execute({'query': question})
            
            return {
                'query': question,
                'response': result['response'],
                'retrieved_docs': result['retrieved_docs'],
                'num_retrieved': len(result['retrieved_docs'])
            }
            
        except Exception as e:
            logger.error(f"Error processing query: {e}")
            return {
                'query': question,
                'response': "An error occurred while processing your query.",
                'retrieved_docs': [],
                'num_retrieved': 0,
                'error': str(e)
            }


async def create_sample_documents() -> Dict[str, str]:
    """Create sample documents for demonstration."""
    return {
        "python_basics.txt": """
Python is a high-level, interpreted programming language with dynamic semantics. 
Its high-level built-in data structures, combined with dynamic typing and dynamic binding, 
make it very attractive for Rapid Application Development, as well as for use as a 
scripting or glue language to connect existing components together.

Python's simple, easy to learn syntax emphasizes readability and therefore reduces 
the cost of program maintenance. Python supports modules and packages, which encourages 
program modularity and code reuse. The Python interpreter and the extensive standard 
library are available in source or binary form without charge for all major platforms, 
and can be freely distributed.
        """.strip(),
        
        "machine_learning.txt": """
Machine Learning is a subset of artificial intelligence (AI) that provides systems 
the ability to automatically learn and improve from experience without being explicitly 
programmed. Machine learning focuses on the development of computer programs that can 
access data and use it to learn for themselves.

The process of learning begins with observations or data, such as examples, direct 
experience, or instruction, in order to look for patterns in data and make better 
decisions in the future based on the examples that we provide. The primary aim is 
to allow the computers to learn automatically without human intervention or assistance 
and adjust actions accordingly.
        """.strip(),
        
        "web_development.txt": """
Web development is the work involved in developing a website for the Internet or an intranet. 
Web development can range from developing a simple single static page of plain text to complex 
web applications, electronic businesses, and social network services.

A more comprehensive list of tasks to which Web development commonly refers, may include 
Web engineering, Web design, Web content development, client liaison, client-side/server-side 
scripting, Web server and network security configuration, and e