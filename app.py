"""
RAG Chatbot Application
Single-file Streamlit application for the knowledge base Q&A system
"""

import streamlit as st
import os
import tempfile
from pathlib import Path
from typing import List, Dict, Any, Optional
import numpy as np
from dotenv import load_dotenv

# Third-party libraries
from zhipuai import ZhipuAI
from sentence_transformers import SentenceTransformer
import faiss
from langchain.text_splitter import RecursiveCharacterTextSplitter

# Document loaders
from PyPDF2 import PdfReader
from docx import Document
import pandas as pd

# Load environment variables
load_dotenv()

# ==========================================
# Document Processor Class
# ==========================================

class DocumentProcessor:
    """Process various document formats and split into chunks"""
    
    SUPPORTED_EXTENSIONS = {'.pdf', '.txt', '.docx', '.doc', '.csv', '.xlsx', '.xls', '.md'}
    
    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", "。", ".", " ", ""]
        )
    
    def load_document(self, file_path: str) -> str:
        """Load a single document and return its text content"""
        ext = Path(file_path).suffix.lower()
        
        if ext == '.pdf':
            return self._load_pdf(file_path)
        elif ext == '.txt' or ext == '.md':
            return self._load_text(file_path)
        elif ext in ['.docx', '.doc']:
            return self._load_docx(file_path)
        elif ext == '.csv':
            return self._load_csv(file_path)
        elif ext in ['.xlsx', '.xls']:
            return self._load_excel(file_path)
        else:
            raise ValueError(f"Unsupported file format: {ext}")
    
    def _load_pdf(self, file_path: str) -> str:
        """Extract text from PDF"""
        text = ""
        try:
            reader = PdfReader(file_path)
            for page in reader.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
        except Exception as e:
            raise Exception(f"Error reading PDF: {str(e)}")
        return text
    
    def _load_text(self, file_path: str) -> str:
        """Load plain text file"""
        encodings = ['utf-8', 'gbk', 'gb2312', 'latin-1']
        for encoding in encodings:
            try:
                with open(file_path, 'r', encoding=encoding) as f:
                    return f.read()
            except UnicodeDecodeError:
                continue
        raise Exception("Unable to decode text file with supported encodings")
    
    def _load_docx(self, file_path: str) -> str:
        """Extract text from Word document"""
        try:
            doc = Document(file_path)
            text = ""
            for para in doc.paragraphs:
                text += para.text + "\n"
            # Also extract text from tables
            for table in doc.tables:
                for row in table.rows:
                    row_text = [cell.text for cell in row.cells]
                    text += " | ".join(row_text) + "\n"
            return text
        except Exception as e:
            raise Exception(f"Error reading DOCX: {str(e)}")
    
    def _load_csv(self, file_path: str) -> str:
        """Convert CSV to text"""
        try:
            df = pd.read_csv(file_path)
            return df.to_string()
        except Exception as e:
            raise Exception(f"Error reading CSV: {str(e)}")
    
    def _load_excel(self, file_path: str) -> str:
        """Convert Excel to text"""
        try:
            df = pd.read_excel(file_path)
            return df.to_string()
        except Exception as e:
            raise Exception(f"Error reading Excel: {str(e)}")
    
    def process_uploaded_file(self, uploaded_file) -> List[Dict[str, Any]]:
        """Process a Streamlit uploaded file and return chunks with metadata"""
        
        # Save uploaded file temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded_file.name).suffix) as tmp_file:
            tmp_file.write(uploaded_file.getvalue())
            tmp_path = tmp_file.name
        
        try:
            # Load document content
            content = self.load_document(tmp_path)
            
            # Split into chunks
            chunks = self.text_splitter.split_text(content)
            
            # Create documents with metadata
            documents = []
            for i, chunk in enumerate(chunks):
                documents.append({
                    'content': chunk,
                    'metadata': {
                        'source': uploaded_file.name,
                        'chunk_id': i,
                        'total_chunks': len(chunks)
                    }
                })
            
            return documents
            
        finally:
            # Clean up temp file
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)

# ==========================================
# RAG Engine Classes
# ==========================================

class EmbeddingModel:
    """Wrapper for embedding model"""
    
    def __init__(self, model_name: str = None):
        self.model_name = model_name or os.getenv('EMBEDDING_MODEL', 'paraphrase-multilingual-MiniLM-L12-v2')
        # Initialize with specific device if needed, default is mostly fine for CPU/small models
        self.model = SentenceTransformer(self.model_name)
        self.dimension = self.model.get_sentence_embedding_dimension()
    
    def embed(self, texts: List[str]) -> np.ndarray:
        """Generate embeddings for a list of texts"""
        # normalize_embeddings=True usually helps with cosine similarity (inner product)
        return self.model.encode(texts, normalize_embeddings=True)
    
    def embed_single(self, text: str) -> np.ndarray:
        """Generate embedding for a single text"""
        return self.model.encode([text], normalize_embeddings=True)[0]


class VectorStore:
    """FAISS-based vector store for document retrieval"""
    
    def __init__(self, embedding_model: EmbeddingModel):
        self.embedding_model = embedding_model
        self.dimension = embedding_model.dimension
        self.index = faiss.IndexFlatIP(self.dimension)  # Inner product for cosine similarity
        self.documents: List[Dict[str, Any]] = []
    
    def add_documents(self, documents: List[Dict[str, Any]]):
        """Add documents to the vector store"""
        if not documents:
            return
        
        # Extract texts
        texts = [doc['content'] for doc in documents]
        
        # Generate embeddings
        embeddings = self.embedding_model.embed(texts)
        
        # Add to FAISS index
        self.index.add(embeddings.astype('float32'))
        
        # Store documents
        self.documents.extend(documents)
    
    def search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """Search for similar documents"""
        if self.index.ntotal == 0:
            return []
        
        # Generate query embedding
        query_embedding = self.embedding_model.embed_single(query)
        
        # Search
        scores, indices = self.index.search(
            query_embedding.reshape(1, -1).astype('float32'),
            min(top_k, self.index.ntotal)
        )
        
        # Return results with scores
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < len(self.documents):
                result = self.documents[idx].copy()
                result['score'] = float(score)
                results.append(result)
        
        return results
    
    def clear(self):
        """Clear the vector store"""
        self.index = faiss.IndexFlatIP(self.dimension)
        self.documents = []
    
    @property
    def document_count(self) -> int:
        """Return number of documents in store"""
        return len(self.documents)


class ZhipuAIGenerator:
    """ZhipuAI GLM-4 based text generator"""
    
    def __init__(self, api_key: str = None, model: str = None):
        self.api_key = api_key or os.getenv('ZHIPUAI_API_KEY')
        if not self.api_key:
            raise ValueError("ZhipuAI API key not found. Please set ZHIPUAI_API_KEY in .env file or Streamlit secrets.")
        
        self.model = model or os.getenv('ZHIPUAI_MODEL', 'glm-4')
        self.client = ZhipuAI(api_key=self.api_key)
    
    def generate_stream(self, prompt: str, context: str, chat_history: List[Dict] = None):
        """Generate streaming response using ZhipuAI GLM-4"""
        
        system_message = f"""You are a helpful assistant for answering questions based on the company's knowledge base.
Use the following context to answer the user's question accurately.

Context from Knowledge Base:
{context}

Instructions:
- Answer based on the provided context
- Be concise and accurate
- If the context doesn't contain relevant information, say so
- Respond in the same language as the user's question"""

        messages = [{"role": "system", "content": system_message}]
        
        if chat_history:
            for msg in chat_history[-6:]:
                messages.append(msg)
        
        messages.append({"role": "user", "content": prompt})
        
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=0.7,
                max_tokens=2000,
                stream=True,
            )
            
            for chunk in response:
                if chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content
                    
        except Exception as e:
            yield f"Error: {str(e)}"


class RAGEngine:
    """Main RAG Engine combining all components"""
    
    def __init__(self):
        self.chunk_size = int(os.getenv('CHUNK_SIZE', 500))
        self.chunk_overlap = int(os.getenv('CHUNK_OVERLAP', 50))
        self.top_k = int(os.getenv('TOP_K_RESULTS', 5))
        
        # Initialize components
        self.embedding_model = EmbeddingModel()
        self.vector_store = VectorStore(self.embedding_model)
        try:
            self.generator = ZhipuAIGenerator()
        except ValueError as e:
            print(f"Warning: Generator not initialized. {e}")
            self.generator = None
        
        self.doc_processor = DocumentProcessor(self.chunk_size, self.chunk_overlap)
    
    def process_and_add_file(self, uploaded_file) -> int:
        """Process an uploaded file and add to vector store"""
        documents = self.doc_processor.process_uploaded_file(uploaded_file)
        self.vector_store.add_documents(documents)
        return len(documents)
    
    def query_stream(self, question: str, chat_history: List[Dict] = None):
        """Query the RAG system with streaming response"""
        if not self.generator:
             yield {
                'type': 'error',
                'content': "ZhipuAI API Key is missing. Please configure it in .env or secrets."
            }
             return

        # Retrieve relevant documents
        relevant_docs = self.vector_store.search(question, self.top_k)
        
        if not relevant_docs:
            yield {
                'type': 'error',
                'content': "The knowledge base is empty. Please upload some documents first."
            }
            return
        
        # Build context
        context_parts = []
        sources = set()
        for doc in relevant_docs:
            context_parts.append(f"[Source: {doc['metadata']['source']}]\n{doc['content']}")
            sources.add(doc['metadata']['source'])
        
        context = "\n\n---\n\n".join(context_parts)
        
        # Yield sources first
        yield {
            'type': 'sources',
            'content': list(sources)
        }
        
        # Stream the answer
        for chunk in self.generator.generate_stream(question, context, chat_history):
            yield {
                'type': 'answer',
                'content': chunk
            }
    
    def clear_knowledge_base(self):
        """Clear all documents from the knowledge base"""
        self.vector_store.clear()
    
    @property
    def document_count(self) -> int:
        """Get number of document chunks in knowledge base"""
        return self.vector_store.document_count

# ==========================================
# Streamlit Application
# ==========================================

# Page configuration
st.set_page_config(
    page_title="Knowledge Base Chatbot",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .stApp {
        max-width: 1200px;
        margin: 0 auto;
    }
    
    .chat-message {
        padding: 1rem;
        border-radius: 0.5rem;
        margin-bottom: 1rem;
        display: flex;
        flex-direction: column;
    }
</style>
""", unsafe_allow_html=True)


def initialize_rag_engine():
    """Initialize RAG engine in session state"""
    if 'rag_engine' not in st.session_state:
        try:
            # We check for API Key inside RAGEngine/ZhipuAIGenerator init
            # But let's verify if we even have the env var loaded or secrets
            if not os.getenv('ZHIPUAI_API_KEY') and 'ZHIPUAI_API_KEY' not in st.secrets:
                 st.warning("⚠️ No API Key found. The chatbot cannot generate answers without ZHIPUAI_API_KEY.")
            
            st.session_state.rag_engine = RAGEngine()
            st.session_state.initialized = True
        except Exception as e:
            st.error(f"Failed to initialize RAG engine: {str(e)}")
            st.session_state.initialized = False
            return False
    return True


def initialize_session_state():
    """Initialize session state variables"""
    if 'chat_history' not in st.session_state:
        st.session_state.chat_history = []
    
    if 'messages' not in st.session_state:
        st.session_state.messages = []
    
    if 'uploaded_files' not in st.session_state:
        st.session_state.uploaded_files = []


def render_sidebar():
    """Render the sidebar with file upload and settings"""
    with st.sidebar:
        st.title("📚 Knowledge Base")
        
        # File upload section
        st.subheader("Upload Documents")
        
        uploaded_files = st.file_uploader(
            "Upload your knowledge base files",
            type=['pdf', 'txt', 'docx', 'csv', 'xlsx', 'md'],
            accept_multiple_files=True,
            help="Supported formats: PDF, TXT, DOCX, CSV, XLSX, MD"
        )
        
        if uploaded_files:
            if st.button("📥 Process Files", type="primary", use_container_width=True):
                process_uploaded_files(uploaded_files)
        
        st.divider()
        
        # Knowledge base statistics
        st.subheader("📊 Statistics")
        
        if st.session_state.get('initialized', False):
            doc_count = st.session_state.rag_engine.document_count
            col1, col2 = st.columns(2)
            
            with col1:
                st.metric("Chunks", doc_count)
            
            with col2:
                st.metric("Files", len(st.session_state.uploaded_files))
            
            # List uploaded files
            if st.session_state.uploaded_files:
                st.subheader("📁 Uploaded Files")
                for file in st.session_state.uploaded_files:
                    st.text(f"• {file}")
        
        st.divider()
        
        # Actions
        st.subheader("⚙️ Actions")
        
        col1, col2 = st.columns(2)
        
        with col1:
            if st.button("🗑️ Clear KB", use_container_width=True):
                clear_knowledge_base()
        
        with col2:
            if st.button("🔄 Clear Chat", use_container_width=True):
                clear_chat()
        
        st.divider()
        
        # About section
        with st.expander("ℹ️ About"):
            st.markdown("""
            **RAG Chatbot**
            
            This chatbot uses Retrieval-Augmented Generation (RAG) 
            to answer questions based on your uploaded documents.
            
            **Powered by:**
            - ZhipuAI GLM-4
            - FAISS Vector Store
            - Sentence Transformers
            """)


def process_uploaded_files(uploaded_files):
    """Process uploaded files and add to knowledge base"""
    if not st.session_state.get('initialized', False):
        st.error("RAG engine not initialized.")
        return
    
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    total_chunks = 0
    
    for i, file in enumerate(uploaded_files):
        status_text.text(f"Processing: {file.name}")
        
        try:
            chunks_added = st.session_state.rag_engine.process_and_add_file(file)
            total_chunks += chunks_added
            
            if file.name not in st.session_state.uploaded_files:
                st.session_state.uploaded_files.append(file.name)
            
        except Exception as e:
            st.error(f"Error processing {file.name}: {str(e)}")
        
        progress_bar.progress((i + 1) / len(uploaded_files))
    
    status_text.empty()
    progress_bar.empty()
    
    st.success(f"✅ Processed {len(uploaded_files)} files, added {total_chunks} chunks to knowledge base!")
    st.rerun()


def clear_knowledge_base():
    """Clear the knowledge base"""
    if st.session_state.get('initialized', False):
        st.session_state.rag_engine.clear_knowledge_base()
        st.session_state.uploaded_files = []
        st.success("Knowledge base cleared!")
        st.rerun()


def clear_chat():
    """Clear chat history"""
    st.session_state.chat_history = []
    st.session_state.messages = []
    st.rerun()


def render_chat_interface():
    """Render the main chat interface"""
    st.title("🤖 Knowledge Base Chatbot")
    
    # Check if initialized
    if not st.session_state.get('initialized', False):
        return
    
    # Check if knowledge base is empty
    if st.session_state.rag_engine.document_count == 0:
        st.info("👈 Upload documents in the sidebar to get started!")
        return
    
    # Display chat messages
    chat_container = st.container()
    
    with chat_container:
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
                
                # Show sources if available
                if message.get("sources"):
                    st.caption("📚 Sources: " + ", ".join(message["sources"]))
    
    # Chat input
    if prompt := st.chat_input("Ask a question about your knowledge base..."):
        # Add user message
        st.session_state.messages.append({"role": "user", "content": prompt})
        
        with st.chat_message("user"):
            st.markdown(prompt)
        
        # Generate response
        with st.chat_message("assistant"):
            message_placeholder = st.empty()
            sources_placeholder = st.empty()
            
            # Build chat history for context
            chat_history = []
            for msg in st.session_state.messages[:-1]:  # Exclude current message
                chat_history.append({
                    "role": msg["role"],
                    "content": msg["content"]
                })
            
            try:
                # Use streaming response
                full_response = ""
                sources = []
                
                for chunk in st.session_state.rag_engine.query_stream(prompt, chat_history):
                    if chunk['type'] == 'sources':
                        sources = chunk['content']
                    elif chunk['type'] == 'answer':
                        full_response += chunk['content']
                        message_placeholder.markdown(full_response + "▌")
                    elif chunk['type'] == 'error':
                        message_placeholder.error(chunk['content'])
                        return
                
                message_placeholder.markdown(full_response)
                
                if sources:
                    sources_placeholder.caption("📚 Sources: " + ", ".join(sources))
                
                # Add to message history
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": full_response,
                    "sources": sources
                })
                
            except Exception as e:
                st.error(f"Error generating response: {str(e)}")


def main():
    """Main application entry point"""
    # Initialize session state
    initialize_session_state()
    
    # Initialize RAG engine
    initialize_rag_engine()
    
    # Render sidebar
    render_sidebar()
    
    # Render main chat interface
    render_chat_interface()


if __name__ == "__main__":
    main()
