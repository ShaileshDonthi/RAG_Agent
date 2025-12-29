import os
import logging
from typing import List
from datetime import datetime
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
import requests
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI
app = FastAPI(
    title="Minimal RAG Microservice",
    description="A lightweight RAG service using FastAPI and Hugging Face Inference API",
    version="1.0.0"
)

# Constants
CHUNK_SIZE = 400
CHUNK_OVERLAP = 50
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
HF_API_URL = "https://router.huggingface.co/models/mistralai/Mistral-7B-v0.1"
HF_API_TOKEN = "" ###Enter your key here

model_name = "gpt2"  # Smaller model for testing
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    device_map="auto",
    torch_dtype=torch.float16
)

# Initialize models and storage
embedding_model = SentenceTransformer(MODEL_NAME)
headers = {
    "Authorization": f"Bearer {HF_API_TOKEN}",
    "Content-Type": "application/json"
}
vector_store = []
documents = {}
doc_counter = 0

class DocumentChunk(BaseModel):
    text: str
    embedding: List[float]
    doc_id: str
    chunk_index: int

class IngestRequest(BaseModel):
    documents: List[str]

class IngestResponse(BaseModel):
    status: str
    chunks_indexed: int

class QueryRequest(BaseModel):
    question: str
    top_k: int = 3

class QueryResponse(BaseModel):
    answer: str
    sources: List[str]

def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[str]:
    """Split text into overlapping chunks."""
    chunks = []
    start = 0
    text_length = len(text)
    
    while start < text_length:
        end = min(start + chunk_size, text_length)
        chunks.append(text[start:end].strip())
        
        if end == text_length:
            break
            
        start = end - overlap
        
    return chunks

def get_embedding(text: str) -> List[float]:
    """Generate embedding for a given text."""
    return embedding_model.encode(text, normalize_embeddings=True).tolist()

def cosine_similarity(a: List[float], b: List[float]) -> float:
    """Compute cosine similarity between two vectors."""
    a_np = np.array(a)
    b_np = np.array(b)
    return float(np.dot(a_np, b_np) / (np.linalg.norm(a_np) * np.linalg.norm(b_np)))

from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

# Initialize the model and tokenizer
model_name = "mistralai/Mistral-7B-v0.1"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name, device_map="auto", torch_dtype=torch.float16)

def query_llm(prompt: str) -> str:
    """Generate a response using the local Hugging Face model."""
    try:
        # Tokenize the input
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        
        # Generate a response
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=150,
                temperature=0.7,
                do_sample=True,
                top_p=0.9,
            )
        
        # Decode the response
        response = tokenizer.decode(outputs[0], skip_special_tokens=True)
        return response
    
    except Exception as e:
        logger.error(f"Error generating response: {str(e)}")
        return f"I encountered an error: {str(e)}"

@app.post("/ingest", response_model=IngestResponse)
async def ingest_documents(request: IngestRequest) -> IngestResponse:
    """Ingest documents and store their embeddings."""
    global doc_counter
    chunks_added = 0
    
    for doc_text in request.documents:
        doc_id = f"doc_{doc_counter}"
        doc_counter += 1
        
        # Split document into chunks
        chunks = chunk_text(doc_text)
        
        # Process each chunk
        for i, chunk in enumerate(chunks):
            # Generate embedding
            embedding = get_embedding(chunk)
            
            # Create and store chunk
            chunk_obj = DocumentChunk(
                text=chunk,
                embedding=embedding,
                doc_id=doc_id,
                chunk_index=i
            )
            
            vector_store.append(chunk_obj)
            chunks_added += 1
        
        # Store the full document
        documents[doc_id] = doc_text
    
    return IngestResponse(
        status="success",
        chunks_indexed=chunks_added
    )

@app.post("/query", response_model=QueryResponse)
async def query_documents(request: QueryRequest) -> QueryResponse:
    """Query the document store and generate an answer."""
    if not vector_store:
        raise HTTPException(status_code=400, detail="No documents have been ingested yet")
    
    # Get query embedding
    query_embedding = get_embedding(request.question)
    
    # Calculate similarities
    similarities = []
    for chunk in vector_store:
        similarity = cosine_similarity(query_embedding, chunk.embedding)
        similarities.append((similarity, chunk))
    
    # Sort by similarity and get top-k
    similarities.sort(reverse=True, key=lambda x: x[0])
    top_chunks = [chunk for _, chunk in similarities[:request.top_k]]
    
    # Log the query and retrieved chunks
    log_entry = {
        "timestamp": datetime.utcnow().isoformat(),
        "question": request.question,
        "retrieved_chunks": [{
            "text": chunk.text,
            "similarity": similarities[i][0],
            "doc_id": chunk.doc_id,
            "chunk_index": chunk.chunk_index
        } for i, chunk in enumerate(top_chunks)]
    }
    logger.info(f"Query processed: {log_entry}")
    
    # Prepare context for LLM
    context = "\n\n".join([chunk.text for chunk in top_chunks])
    
    # Create prompt
    prompt = f"""Answer the question based on the context below. If the context doesn't contain the answer, say "I don't know."

Context:
{context}

Question: {request.question}

Answer:"""
    
    # Get answer from LLM
    try:
        answer = query_llm(prompt)
    except Exception as e:
        logger.error(f"Error generating answer: {str(e)}")
        answer = "I'm sorry, I encountered an error while generating an answer."
    
    return QueryResponse(
        answer=answer,
        sources=[chunk.text for chunk in top_chunks]
    )

def load_document(filepath: str) -> str:
    """Load and return the content of a text file."""
    try:
        with open(filepath, 'r', encoding='utf-8') as file:
            return file.read()
    except Exception as e:
        logger.error(f"Error loading document: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error loading document: {str(e)}")

# Load and process the document when the application starts
@app.on_event("startup")
async def startup_event():
    try:
        # Load the document
        document_path = r"C:\Users\Shailesh\Desktop\New folder\CascadeProjects\windsurf-project\Franken.txt"
        document_text = load_document(document_path)
        
        # Ingest the document
        await ingest_documents(IngestRequest(documents=[document_text]))
        logger.info("Document loaded and processed successfully")
    except Exception as e:
        logger.error(f"Error during startup: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8009)