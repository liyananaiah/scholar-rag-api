import chromadb
from chromadb.utils import embedding_functions
from typing import List, Dict, Any
from app.config import settings
import logging

logger = logging.getLogger(__name__)

class VectorStore:
    def __init__(self):
        logger.info(f"Initializing ChromaDB persistent client at {settings.chroma_db_dir}...")
        self.client = chromadb.PersistentClient(path=settings.chroma_db_dir)
        
        logger.info(f"Loading embedding model: {settings.embedding_model} (this may take a moment on first run)...")
        self.embedding_function = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=settings.embedding_model
        )
        
        self.collection = self.client.get_or_create_collection(
            name="research_papers",
            embedding_function=self.embedding_function
        )
        logger.info("ChromaDB vector store initialized successfully.")
        
    def add_documents(self, chunks: List[Dict[str, Any]]) -> None:
        """
        Add text chunks with page metadata to ChromaDB.
        """
        if not chunks:
            return
            
        documents = [c["text"] for c in chunks]
        metadatas = [c["metadata"] for c in chunks]
        
        # Generate unique IDs based on filename, page, and chunk index to avoid collisions
        ids = []
        for idx, chunk in enumerate(chunks):
            source_clean = re_sub_special_chars(chunk["metadata"]["source"])
            page = chunk["metadata"]["page"]
            ids.append(f"{source_clean}_p{page}_c{idx}")
            
        self.collection.add(
            documents=documents,
            metadatas=metadatas,
            ids=ids
        )
        logger.info(f"Successfully added {len(chunks)} chunks to vector store.")
        
    def search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """
        Search for top_k most similar chunks matching the query.
        """
        results = self.collection.query(
            query_texts=[query],
            n_results=top_k
        )
        
        formatted_results = []
        if results and results["documents"]:
            docs = results["documents"][0]
            metas = results["metadatas"][0] if results["metadatas"] else []
            ids = results["ids"][0]
            distances = results["distances"][0] if "distances" in results and results["distances"] else [0.0] * len(docs)
            
            for doc, meta, doc_id, dist in zip(docs, metas, ids, distances):
                formatted_results.append({
                    "id": doc_id,
                    "text": doc,
                    "metadata": meta,
                    "distance": float(dist)
                })
        return formatted_results

    def list_uploaded_papers(self) -> List[str]:
        """
        Retrieve unique source paper filenames stored in ChromaDB.
        """
        try:
            # Retrieve all metadatas to scan for unique source filenames
            data = self.collection.get(include=["metadatas"])
            if data and data["metadatas"]:
                sources = set(meta["source"] for meta in data["metadatas"] if meta and "source" in meta)
                return sorted(list(sources))
        except Exception as e:
            logger.error(f"Error listing papers: {e}")
        return []

    def clear_database(self) -> None:
        """
        Clear all documents in the vector store.
        """
        try:
            self.client.delete_collection(name="research_papers")
            logger.info("Deleted existing collection 'research_papers'.")
        except Exception as e:
            logger.warning(f"Could not delete collection: {e}")
            
        self.collection = self.client.get_or_create_collection(
            name="research_papers",
            embedding_function=self.embedding_function
        )
        logger.info("Re-created collection 'research_papers'.")

def re_sub_special_chars(s: str) -> str:
    """Helper to sanitize filename for use in DB IDs."""
    import re
    return re.sub(r'[^a-zA-Z0-9_-]', '_', s)

# Lazy initialization singleton helper
_vector_store_instance = None

def get_vector_store() -> VectorStore:
    global _vector_store_instance
    if _vector_store_instance is None:
        _vector_store_instance = VectorStore()
    return _vector_store_instance
