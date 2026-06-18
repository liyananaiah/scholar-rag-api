import fitz  # PyMuPDF
import re
from typing import List, Dict, Any

def clean_text(text: str) -> str:
    """Normalize whitespace and clean up basic text extraction artifacts."""
    # Replace multiple spaces/newlines with a single space
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

def chunk_text(text: str, filename: str, page_num: int, chunk_size: int = 800, chunk_overlap: int = 150) -> List[Dict[str, Any]]:
    """
    Split text into overlapping chunks. 
    Each chunk retains metadata about its source file and page number.
    """
    cleaned = clean_text(text)
    if not cleaned:
        return []

    chunks = []
    text_len = len(cleaned)
    
    # If the text is shorter than the chunk size, return it as a single chunk
    if text_len <= chunk_size:
        return [{
            "text": cleaned,
            "metadata": {
                "source": filename,
                "page": page_num
            }
        }]

    start = 0
    while start < text_len:
        end = start + chunk_size
        chunk_data = cleaned[start:end]
        
        # If this is not the first chunk, try to adjust start to avoid splitting words
        # (Only if we can find a space nearby to make it look cleaner)
        adjusted_start = start
        if start > 0:
            # Look back up to 15 chars for a space
            lookback = max(0, start - 15)
            space_idx = cleaned.rfind(' ', lookback, start)
            if space_idx != -1:
                adjusted_start = space_idx + 1
        
        # Adjust end to avoid splitting words, unless we're at the very end
        adjusted_end = end
        if end < text_len:
            # Look ahead up to 15 chars for a space
            lookahead = min(text_len, end + 15)
            space_idx = cleaned.find(' ', end, lookahead)
            if space_idx != -1:
                adjusted_end = space_idx
        
        chunk_text_str = cleaned[adjusted_start:adjusted_end].strip()
        if chunk_text_str:
            chunks.append({
                "text": chunk_text_str,
                "metadata": {
                    "source": filename,
                    "page": page_num
                }
            })
            
        # Move forward by chunk_size - chunk_overlap
        # Ensure we always make progress to avoid infinite loops
        progress = chunk_size - chunk_overlap
        if progress <= 0:
            progress = 1
        start += progress
        
    return chunks

def extract_and_chunk_pdf(file_bytes: bytes, filename: str) -> List[Dict[str, Any]]:
    """
    Reads a PDF from bytes, extracts text page by page,
    and returns a list of text chunks with page-level metadata.
    """
    all_chunks = []
    
    # Open PDF from memory stream
    with fitz.open(stream=file_bytes, filetype="pdf") as doc:
        for page_idx, page in enumerate(doc):
            page_num = page_idx + 1  # 1-based page numbers
            text = page.get_text()
            
            # Extract and chunk this page
            page_chunks = chunk_text(text, filename, page_num)
            all_chunks.extend(page_chunks)
            
    return all_chunks
