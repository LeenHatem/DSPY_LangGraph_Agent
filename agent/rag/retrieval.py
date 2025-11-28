"""TF-IDF based document retrieval for RAG."""

import os
import re
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np


@dataclass
class Chunk:
    """A document chunk with metadata."""
    id: str
    content: str
    source: str
    score: float = 0.0


class DocumentRetriever:
    """TF-IDF based document retriever."""
    
    def __init__(self, docs_dir: str = "docs"):
        self.docs_dir = Path(docs_dir)
        self.chunks: List[Chunk] = []
        self.vectorizer: Optional[TfidfVectorizer] = None
        self.tfidf_matrix = None
        self._load_and_index_documents()
    
    def _load_and_index_documents(self):
        """Load documents and create TF-IDF index."""
        self.chunks = []
        
        if not self.docs_dir.exists():
            raise FileNotFoundError(f"Docs directory not found: {self.docs_dir}")
        
        # Load all markdown files
        for md_file in self.docs_dir.glob("*.md"):
            content = md_file.read_text(encoding='utf-8')
            source = md_file.stem  # filename without extension
            
            # Split into chunks by sections (## headers)
            chunks = self._split_into_chunks(content, source)
            self.chunks.extend(chunks)
        
        if not self.chunks:
            raise ValueError("No documents found to index")
        
        # Create TF-IDF index
        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            stop_words='english',
            ngram_range=(1, 2),
            max_features=1000
        )
        
        texts = [chunk.content for chunk in self.chunks]
        self.tfidf_matrix = self.vectorizer.fit_transform(texts)
    
    def _split_into_chunks(self, content: str, source: str) -> List[Chunk]:
        """Split document content into chunks by sections."""
        chunks = []
        
        # Split by ## headers
        sections = re.split(r'\n(?=##\s)', content)
        
        for i, section in enumerate(sections):
            section = section.strip()
            if not section:
                continue
            
            chunk_id = f"{source}::chunk{i}"
            chunks.append(Chunk(
                id=chunk_id,
                content=section,
                source=source
            ))
        
        # If no sections found, treat entire document as one chunk
        if not chunks and content.strip():
            chunks.append(Chunk(
                id=f"{source}::chunk0",
                content=content.strip(),
                source=source
            ))
        
        return chunks
    
    def retrieve(self, query: str, top_k: int = 3) -> List[Chunk]:
        """Retrieve top-k relevant chunks for a query."""
        if not self.vectorizer or self.tfidf_matrix is None:
            return []
        
        # Transform query
        query_vector = self.vectorizer.transform([query])
        
        # Calculate similarities
        similarities = cosine_similarity(query_vector, self.tfidf_matrix).flatten()
        
        # Get top-k indices
        top_indices = np.argsort(similarities)[::-1][:top_k]
        
        # Create result chunks with scores
        results = []
        for idx in top_indices:
            if similarities[idx] > 0:  # Only include if there's some relevance
                chunk = Chunk(
                    id=self.chunks[idx].id,
                    content=self.chunks[idx].content,
                    source=self.chunks[idx].source,
                    score=float(similarities[idx])
                )
                results.append(chunk)
        
        return results
    
    def get_chunk_by_id(self, chunk_id: str) -> Optional[Chunk]:
        """Get a specific chunk by its ID."""
        for chunk in self.chunks:
            if chunk.id == chunk_id:
                return chunk
        return None
    
    def get_all_chunks(self) -> List[Chunk]:
        """Get all indexed chunks."""
        return self.chunks


# Singleton instance
_retriever_instance: Optional[DocumentRetriever] = None


def get_retriever(docs_dir: str = "docs") -> DocumentRetriever:
    """Get or create the retriever singleton."""
    global _retriever_instance
    if _retriever_instance is None:
        _retriever_instance = DocumentRetriever(docs_dir)
    return _retriever_instance