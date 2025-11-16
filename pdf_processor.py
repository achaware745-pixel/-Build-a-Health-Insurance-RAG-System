from llama_index.core import SimpleDirectoryReader
from llama_index.readers.file import PyMuPDFReader
import PyPDF2
from typing import List, Dict
import os

class PDFProcessor:
    """Extract text from PDF documents with page tracking"""
    
    def __init__(self):
        self.pdf_reader = PyMuPDFReader()
    
    def extract_text_from_pdf(self, pdf_path: str) -> List[Dict]:
        """
        Extract text from PDF with page numbers
        
        Returns:
            List of dicts with 'text', 'page', 'source' keys
        """
        documents = []
        
        try:
            with open(pdf_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                filename = os.path.basename(pdf_path)
                
                for page_num, page in enumerate(pdf_reader.pages, start=1):
                    text = page.extract_text()
                    
                    if text.strip():  
                        documents.append({
                            'text': text,
                            'page': page_num,
                            'source': filename,
                            'metadata': {
                                'page_number': page_num,
                                'source_file': filename
                            }
                        })
            
            return documents
            
        except Exception as e:
            print(f"Error extracting from {pdf_path}: {str(e)}")
            return []
    
    def process_multiple_pdfs(self, pdf_paths: List[str]) -> List[Dict]:
        """Process multiple PDF files"""
        all_documents = []
        
        for pdf_path in pdf_paths:
            docs = self.extract_text_from_pdf(pdf_path)
            all_documents.extend(docs)
        
        return all_documents
    
    def extract_from_uploaded_file(self, uploaded_file) -> List[Dict]:
        """Extract text from Streamlit uploaded file"""
        import tempfile
        
        with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf') as tmp_file:
            tmp_file.write(uploaded_file.getvalue())
            tmp_path = tmp_file.name
        
        try:
            documents = self.extract_text_from_pdf(tmp_path)
            return documents
        finally:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)