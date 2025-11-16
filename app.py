import streamlit as st
import os
from src.pdf_processor import PDFProcessor
from src.chunking import DocumentChunker
from src.embeddings import LocalEmbeddings
from src.vector_store import PineconeVectorStore
from src.retriever import Retriever
from src.generator import AnswerGenerator
import config

st.set_page_config(
    page_title="Health Insurance RAG System",
    page_icon="",
    layout="wide"
)

if 'documents_processed' not in st.session_state:
    st.session_state.documents_processed = False
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []

@st.cache_resource
def initialize_components():
    """Initialize all RAG components"""
    return {
        'pdf_processor': PDFProcessor(),
        'chunker': DocumentChunker(),
        'embedder': LocalEmbeddings(),  
        'vector_store': PineconeVectorStore(),
        'retriever': Retriever(),
        'generator': AnswerGenerator()
    }

def process_documents(uploaded_files, chunking_strategy):
    """Process uploaded PDF documents"""
    components = initialize_components()
    
    with st.spinner("Processing documents..."):
        all_documents = []
        for uploaded_file in uploaded_files:
            docs = components['pdf_processor'].extract_from_uploaded_file(uploaded_file)
            all_documents.extend(docs)
        
        st.success(f" Extracted text from {len(uploaded_files)} file(s), {len(all_documents)} pages")
        
        chunks = components['chunker'].chunk_documents(all_documents, strategy=chunking_strategy)
        st.success(f" Created {len(chunks)} chunks using {chunking_strategy} strategy")
        
        with st.spinner("Generating embeddings... This may take a few minutes."):
            texts = [chunk['text'] for chunk in chunks]
            try:
                embeddings = components['embedder'].generate_embeddings_batch(texts)
                st.success(f" Successfully generated {len(embeddings)} embeddings")
            except Exception as e:
                st.error(f"Failed to generate embeddings: {str(e)}")
                st.error("Please check your Google Gemini API key and try again.")
                st.stop()
        
        with st.spinner("Uploading to vector database..."):
            components['vector_store'].upsert_chunks(chunks, embeddings)
        
        st.success(" All documents processed and indexed!")
        st.session_state.documents_processed = True

def main():
    """Main application"""
    
    st.title(" Health Insurance RAG System")
    st.markdown("Upload your health insurance policy documents and ask questions in natural language")
    
    with st.sidebar:
        st.header("Document Upload")
        
        uploaded_files = st.file_uploader(
            "Upload Policy PDFs",
            type=['pdf'],
            accept_multiple_files=True,
            help="Upload one or more health insurance policy documents"
        )
        
        chunking_strategy = st.selectbox(
            "Chunking Strategy",
            options=['recursive', 'fixed_size', 'semantic'],
            help="Choose how documents are split into chunks"
        )
        
        if uploaded_files:
            if st.button("Process Documents", type="primary"):
                process_documents(uploaded_files, chunking_strategy)
        
        st.markdown("---")
        
        st.header("Settings")
        top_k = st.slider("Number of results to retrieve", 1, 10, 5)
        use_structured = st.checkbox("Use structured responses", value=False)
    
    if not st.session_state.documents_processed:
        st.info("Please upload and process policy documents to start asking questions")
        
        st.markdown("### Example Questions")
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("""
            - What illnesses are excluded from OPD coverage?
            - Is maternity covered? If yes, after what waiting period?
            - What is the maximum no-claim bonus?
            """)
        
        with col2:
            st.markdown("""
            - What happens if I miss a premium payment?
            - Are pre-existing diseases covered?
            - What is the claim settlement process?
            """)
    
    else:
        st.markdown("## Ask Questions")
        
        for message in st.session_state.chat_history:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
        
        if prompt := st.chat_input("Ask a question about your policy..."):
            st.session_state.chat_history.append({"role": "user", "content": prompt})
            
            with st.chat_message("user"):
                st.markdown(prompt)
            
            with st.chat_message("assistant"):
                with st.spinner("Searching policy documents..."):
                    components = initialize_components()
                    
                    retrieved_chunks = components['retriever'].retrieve(
                        prompt, 
                        top_k=top_k
                    )
                    
                    if not retrieved_chunks:
                        response = "I couldn't find relevant information in the policy documents. Please try rephrasing your question or upload additional documents."
                    else:
                        response = components['generator'].generate_answer(
                            prompt,
                            retrieved_chunks
                        )
                
                st.markdown(response)
                
                if retrieved_chunks:
                    with st.expander("View Retrieved Sources"):
                        for i, chunk in enumerate(retrieved_chunks, 1):
                            st.markdown(f"**Source {i}** (Page {chunk['page']}, Score: {chunk['score']:.3f})")
                            st.text(chunk['text'][:500] + "...")
                            st.markdown("---")
            
            st.session_state.chat_history.append({"role": "assistant", "content": response})
        
        if st.button("Clear Chat"):
            st.session_state.chat_history = []
            st.rerun()

if __name__ == "__main__":
    if not config.PINECONE_API_KEY:
        st.error(" Please set PINECONE_API_KEY in your .env file")
        st.stop()
    
    main()