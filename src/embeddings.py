"""
Embeddings module for Claude Skills toolkit.

This module provides utilities for text embeddings, vector storage, and similarity search
to support RAG (Retrieval-Augmented Generation) workflows with Claude.
"""

import asyncio
import json
import logging
import pickle
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from sentence_transformers import SentenceTransformer

try:
    import faiss
    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False
    logging.warning("FAISS not available. Install with: pip install faiss-cpu")

try:
    import chromadb
    from chromadb.config import Settings
    CHROMA_AVAILABLE = True
except ImportError:
    CHROMA_AVAILABLE = False
    logging.warning("ChromaDB not available. Install with: pip install chromadb")


logger = logging.getLogger(__name__)


class EmbeddingModel:
    """Wrapper for sentence transformers embedding models."""
    
    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        device: Optional[str] = None,
        normalize_embeddings: bool = True
    ):
        """
        Initialize the embedding model.
        
        Args:
            model_name: Name of the sentence transformer model
            device: Device to run the model on ('cpu', 'cuda', etc.)
            normalize_embeddings: Whether to normalize embeddings
        """
        self.model_name = model_name
        self.normalize_embeddings = normalize_embeddings
        
        try:
            self.model = SentenceTransformer(model_name, device=device)
            self.embedding_dim = self.model.get_sentence_embedding_dimension()
            logger.info(f"Loaded embedding model: {model_name} (dim: {self.embedding_dim})")
        except Exception as e:
            logger.error(f"Failed to load embedding model {model_name}: {e}")
            raise
    
    def encode(
        self,
        texts: Union[str, List[str]],
        batch_size: int = 32,
        show_progress_bar: bool = False
    ) -> np.ndarray:
        """
        Encode texts into embeddings.
        
        Args:
            texts: Text or list of texts to encode
            batch_size: Batch size for encoding
            show_progress_bar: Whether to show progress bar
            
        Returns:
            Numpy array of embeddings
        """
        try:
            embeddings = self.model.encode(
                texts,
                batch_size=batch_size,
                show_progress_bar=show_progress_bar,
                normalize_embeddings=self.normalize_embeddings
            )
            return embeddings
        except Exception as e:
            logger.error(f"Failed to encode texts: {e}")
            raise
    
    async def encode_async(
        self,
        texts: Union[str, List[str]],
        batch_size: int = 32
    ) -> np.ndarray:
        """
        Asynchronously encode texts into embeddings.
        
        Args:
            texts: Text or list of texts to encode
            batch_size: Batch size for encoding
            
        Returns:
            Numpy array of embeddings
        """
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            None,
            self.encode,
            texts,
            batch_size
        )


class VectorStore:
    """Base class for vector stores."""
    
    def add_texts(
        self,
        texts: List[str],
        embeddings: Optional[np.ndarray] = None,
        metadata: Optional[List[Dict[str, Any]]] = None,
        ids: Optional[List[str]] = None
    ) -> List[str]:
        """Add texts to the vector store."""
        raise NotImplementedError
    
    def similarity_search(
        self,
        query: str,
        k: int = 5,
        filter_metadata: Optional[Dict[str, Any]] = None
    ) -> List[Tuple[str, float]]:
        """Search for similar texts."""
        raise NotImplementedError
    
    def delete(self, ids: List[str]) -> None:
        """Delete texts by IDs."""
        raise NotImplementedError
    
    def save(self, path: Union[str, Path]) -> None:
        """Save the vector store to disk."""
        raise NotImplementedError
    
    @classmethod
    def load(cls, path: Union[str, Path]) -> "VectorStore":
        """Load the vector store from disk."""
        raise NotImplementedError


class FAISSVectorStore(VectorStore):
    """FAISS-based vector store for efficient similarity search."""
    
    def __init__(
        self,
        embedding_model: EmbeddingModel,
        index_type: str = "IndexFlatIP"
    ):
        """
        Initialize FAISS vector store.
        
        Args:
            embedding_model: Embedding model to use
            index_type: Type of FAISS index ('IndexFlatIP', 'IndexFlatL2', etc.)
        """
        if not FAISS_AVAILABLE:
            raise ImportError("FAISS not available. Install with: pip install faiss-cpu")
        
        self.embedding_model = embedding_model
        self.index_type = index_type
        self.index = None
        self.texts: List[str] = []
        self.metadata: List[Dict[str, Any]] = []
        self.ids: List[str] = []
        
    def _create_index(self, dimension: int) -> None:
        """Create FAISS index."""
        if self.index_type == "IndexFlatIP":
            self.index = faiss.IndexFlatIP(dimension)
        elif self.index_type == "IndexFlatL2":
            self.index = faiss.IndexFlatL2(dimension)
        else:
            raise ValueError(f"Unsupported index type: {self.index_type}")
    
    def add_texts(
        self,
        texts: List[str],
        embeddings: Optional[np.ndarray] = None,
        metadata: Optional[List[Dict[str, Any]]] = None,
        ids: Optional[List[str]] = None
    ) -> List[str]:
        """Add texts to the FAISS vector store."""
        try:
            if embeddings is None:
                embeddings = self.embedding_model.encode(texts)
            
            if self.index is None:
                self._create_index(embeddings.shape[1])
            
            # Generate IDs if not provided
            if ids is None:
                ids = [str(uuid.uuid4()) for _ in texts]
            
            # Prepare metadata
            if metadata is None:
                metadata = [{} for _ in texts]
            
            # Add to index
            self.index.add(embeddings.astype(np.float32))
            
            # Store texts, metadata, and IDs
            self.texts.extend(texts)
            self.metadata.extend(metadata)
            self.ids.extend(ids)
            
            logger.info(f"Added {len(texts)} texts to FAISS index")
            return ids
            
        except Exception as e:
            logger.error(f"Failed to add texts to FAISS index: {e}")
            raise
    
    def similarity_search(
        self,
        query: str,
        k: int = 5,
        filter_metadata: Optional[Dict[str, Any]] = None
    ) -> List[Tuple[str, float]]:
        """Search for similar texts in FAISS index."""
        try:
            if self.index is None or len(self.texts) == 0:
                return []
            
            # Encode query
            query_embedding = self.embedding_model.encode([query])
            
            # Search
            scores, indices = self.index.search(query_embedding.astype(np.float32), k)
            
            # Filter results
            results = []
            for score, idx in zip(scores[0], indices[0]):
                if idx == -1:  # FAISS returns -1 for invalid indices
                    continue
                
                # Apply metadata filtering if specified
                if filter_metadata:
                    text_metadata = self.metadata[idx]
                    if not all(
                        text_metadata.get(key) == value
                        for key, value in filter_metadata.items()
                    ):
                        continue
                
                results.append((self.texts[idx], float(score)))
            
            return results
            
        except Exception as e:
            logger.error(f"Failed to search FAISS index: {e}")
            raise
    
    def delete(self, ids: List[str]) -> None:
        """Delete texts by IDs (not efficiently supported by FAISS)."""
        logger.warning("FAISS does not support efficient deletion. Consider rebuilding the index.")
        # For now, we'll just mark as deleted in metadata
        for i, text_id in enumerate(self.ids):
            if text_id in ids:
                self.metadata[i]["_deleted"] = True
    
    def save(self, path: Union[str, Path]) -> None:
        """Save FAISS index and metadata to disk."""
        try:
            path = Path(path)
            path.mkdir(parents=True, exist_ok=True)
            
            # Save FAISS index
            if self.index is not None:
                faiss.write_index(self.index, str(path / "index.faiss"))
            
            # Save metadata
            with open(path / "metadata.json", "w") as f:
                json.dump({
                    "texts": self.texts,
                    "metadata": self.metadata,
                    "ids": self.ids,
                    "index_type": self.index_type,
                    "model_name": self.embedding_model.model_name
                }, f, indent=2)
            
            logger.info(f"Saved FAISS vector store to {path}")
            
        except Exception as e:
            logger.error(f"Failed to save FAISS vector store: {e}")
            raise
    
    @classmethod
    def load(cls, path: Union[str, Path], embedding_model: EmbeddingModel) -> "FAISSVectorStore":
        """Load FAISS vector store from disk."""
        try:
            path = Path(path)
            
            # Load metadata
            with open(path / "metadata.json", "r") as f:
                data = json.load(f)
            
            # Create instance
            instance = cls(embedding_model, data["index_type"])
            instance.texts = data["texts"]
            instance.metadata = data["metadata"]
            instance.ids = data["ids"]
            
            # Load FAISS index
            index_path = path / "index.faiss"
            if index_path.exists():
                instance.index = faiss.read_index(str(index_path))
            
            logger.info(f"Loaded FAISS vector store from {path}")
            return instance
            
        except Exception as e:
            logger.error(f"Failed to load FAISS vector store: {e}")
            raise


class ChromaVectorStore(VectorStore):
    """ChromaDB-based vector store."""
    
    def __init__(
        self,
        embedding_model: EmbeddingModel,
        collection_name: str = "claude_skills",
        persist_directory: Optional[str] = None
    ):
        """
        Initialize ChromaDB vector store.
        
        Args:
            embedding_model: Embedding model to use
            collection_name: Name of the ChromaDB collection
            persist_directory: Directory to persist the database
        """
        if not CHROMA_AVAILABLE:
            raise ImportError("ChromaDB not available. Install with: pip install chromadb")
        
        self.embedding_model = embedding_model
        self.collection_name = collection_name
        
        # Initialize ChromaDB client
        if persist_directory:
            self.client = chromadb.PersistentClient(
                path=persist_directory,
                settings=Settings(anonymized_telemetry=False)
            )
        else:
            self.client = chromadb.Client(
                settings=Settings(anonymized_telemetry=False)
            )
        
        # Get or create collection
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}
        )
        
        logger.info(f"Initialized ChromaDB collection: {collection_name}")
    
    def add_texts(
        self,
        texts: List[str],
        embeddings: Optional[np.ndarray] = None,
        metadata: Optional[List[Dict[str, Any]]] = None,
        ids: Optional[List[str]] = None
    ) -> List[str]:
        """Add texts to ChromaDB collection."""
        try:
            if embeddings is None:
                embeddings = self.embedding_model.encode(texts)
            
            if ids is None:
                ids = [str(uuid.uuid4()) for _ in texts]
            
            if metadata is None:
                metadata = [{} for _ in texts]
            
            # Convert embeddings to list format for ChromaDB
            embeddings_list = embeddings.tolist()
            
            self.collection.add(
                documents=texts,
                embeddings=embeddings_list,
                metadatas=metadata,
                ids=ids
            )
            
            logger.info(f"Added {len(texts)} texts to ChromaDB collection")
            return ids
            
        except Exception as e:
            logger.error(f"Failed to add texts to ChromaDB: {e}")
            raise
    
    def similarity_search(
        self,
        query: str,
        k: int = 5,
        filter_metadata: Optional[Dict[str, Any]] = None
    ) -> List[Tuple[str, float]]:
        """Search for similar texts in ChromaDB collection."""
        try:
            query_embedding = self.embedding_model.encode([query])
            
            results = self.collection.query(
                query_embeddings=query_embedding.tolist(),
                n_results=k,
                where=filter_metadata
            )
            
            # Format results
            formatted_results = []
            if results["documents"] and results["distances"]:
                for doc, distance in zip(results["documents"][0], results["distances"][0]):
                    # Convert distance to similarity score (ChromaDB uses cosine distance)
                    similarity = 1 - distance
                    formatted_results.append((doc, similarity))
            
            return formatted_results
            
        except Exception as e:
            logger.error(f"Failed to search ChromaDB collection: {e}")
            raise
    
    def delete(self, ids: List[str]) -> None:
        """Delete texts by IDs from ChromaDB collection."""
        try:
            self.collection.delete(ids=ids)
            logger.info(f"Deleted {len(ids)} documents from ChromaDB")
        except Exception as e:
            logger.error(f"Failed to delete from ChromaDB: {e}")
            raise
    
    def save(self, path: Union[str, Path]) -> None:
        """ChromaDB with persistent client auto-saves."""
        logger.info("ChromaDB with persistent client auto-saves data")
    
    @classmethod
    def load(cls, path: Union[str, Path], embedding_model: EmbeddingModel, collection_name: str = "claude_skills") -> "ChromaVectorStore":
        """Load ChromaDB vector store from disk."""
        return cls(embedding_model, collection_name, str(path))


class EmbeddingManager:
    """High-level manager for embeddings and vector stores."""
    
    def __init__(
        self,
        embedding_model: Optional[EmbeddingModel] = None,
        