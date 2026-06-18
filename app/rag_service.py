from openai import OpenAI
from app.config import settings
from app.vector_store import get_vector_store
from typing import Dict, Any, List

def generate_answer(query: str, top_k: int = 5) -> Dict[str, Any]:
    """
    Search for relevant text chunks, build a context-augmented prompt, 
    and call OpenAI GPT-4o-mini to generate an answer with citations.
    """
    # 1. Check if the API key is configured
    if not settings.openai_api_key or settings.openai_api_key.startswith("your_"):
        return {
            "answer": (
                "Error: OpenAI API Key is not configured or is using the placeholder. "
                "Please configure a valid `OPENAI_API_KEY` in your `.env` file and restart the server."
            ),
            "sources": []
        }
        
    # 2. Retrieve relevant chunks
    db = get_vector_store()
    relevant_chunks = db.search(query, top_k=top_k)
    
    if not relevant_chunks:
        return {
            "answer": "No relevant documents found. Please upload research papers (PDFs) to start querying.",
            "sources": []
        }
        
    # 3. Format the context blocks for the prompt
    context_blocks = []
    for idx, chunk in enumerate(relevant_chunks):
        source = chunk["metadata"].get("source", "Unknown Paper")
        page = chunk["metadata"].get("page", "Unknown Page")
        text = chunk["text"]
        context_blocks.append(f"--- Chunk {idx + 1} ---\nSource: {source}, Page: {page}\nContent: {text}")
        
    context_str = "\n\n".join(context_blocks)
    
    # 4. Define system instructions for the LLM
    system_prompt = (
        "You are an expert research assistant. Answer the user's question using ONLY the provided context blocks.\n"
        "If the context does not contain the answer, say: 'I cannot find the answer in the uploaded research papers.'\n"
        "Do not make up facts or use outside knowledge. Keep the response accurate to the text.\n\n"
        "CITATIONS RULE:\n"
        "For every claim or statement you write, you MUST cite the source paper name and page number "
        "using the format: [PaperFilename, p. X]. (e.g. [attention_is_all_you_need.pdf, p. 5]).\n"
        "Write the response in structured, readable markdown."
    )
    
    user_prompt = f"Context Blocks:\n{context_str}\n\nQuestion: {query}"
    
    # 5. Call OpenAI API
    try:
        client = OpenAI(api_key=settings.openai_api_key)
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.0  # low temperature for factual accuracy
        )
        answer = response.choices[0].message.content
    except Exception as e:
        return {
            "answer": f"Error calling OpenAI API: {str(e)}",
            "sources": []
        }
        
    # 6. Format sources to return for debugging/reference
    sources = []
    for chunk in relevant_chunks:
        sources.append({
            "source": chunk["metadata"].get("source"),
            "page": chunk["metadata"].get("page"),
            "text": chunk["text"],
            "distance": chunk.get("distance", 0.0)
        })
        
    return {
        "answer": answer,
        "sources": sources
    }
