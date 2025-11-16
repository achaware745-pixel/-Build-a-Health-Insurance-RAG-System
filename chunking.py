from typing import List, Dict
from langchain_text_splitters import RecursiveCharacterTextSplitter, CharacterTextSplitter
import config

class DocumentChunker:
    """Implement multiple chunking strategies"""
    
    def __init__(self, chunk_size: int = config.CHUNK_SIZE, 
                 chunk_overlap: int = config.CHUNK_OVERLAP):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
    
    def fixed_size_chunking(self, documents: List[Dict]) -> List[Dict]:
        """
        Strategy 1: Fixed-size chunking
        Simple, predictable chunks of fixed character length
        """
        splitter = CharacterTextSplitter(
            separator="\n",
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            length_function=len
        )
        
        chunks = []
        chunk_id = 0
        
        for doc in documents:
            text_chunks = splitter.split_text(doc['text'])
            
            for i, chunk_text in enumerate(text_chunks):
                chunks.append({
                    'chunk_id': f"chunk_{chunk_id}",
                    'text': chunk_text,
                    'page': doc['page'],
                    'source': doc['source'],
                    'chunk_index': i,
                    'strategy': 'fixed_size'
                })
                chunk_id += 1
        
        return chunks
    
    def recursive_chunking(self, documents: List[Dict]) -> List[Dict]:
        """
        Strategy 2: Recursive chunking
        Splits on multiple separators hierarchically
        Better preserves semantic meaning
        """
        splitter = RecursiveCharacterTextSplitter(
            separators=["\n\n", "\n", ". ", " ", ""],
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            length_function=len
        )
        
        chunks = []
        chunk_id = 0
        
        for doc in documents:
            text_chunks = splitter.split_text(doc['text'])
            
            for i, chunk_text in enumerate(text_chunks):
                chunks.append({
                    'chunk_id': f"chunk_{chunk_id}",
                    'text': chunk_text,
                    'page': doc['page'],
                    'source': doc['source'],
                    'chunk_index': i,
                    'strategy': 'recursive'
                })
                chunk_id += 1
        
        return chunks
    
    def semantic_chunking(self, documents: List[Dict]) -> List[Dict]:
        """
        Strategy 3: Semantic chunking
        Splits based on semantic boundaries (paragraphs, sections)
        """
        chunks = []
        chunk_id = 0
        
        for doc in documents:
            paragraphs = doc['text'].split('\n\n')
            
            current_chunk = ""
            chunk_index = 0
            
            for para in paragraphs:
                para = para.strip()
                if not para:
                    continue
                
                if len(current_chunk) + len(para) > self.chunk_size and current_chunk:
                    chunks.append({
                        'chunk_id': f"chunk_{chunk_id}",
                        'text': current_chunk.strip(),
                        'page': doc['page'],
                        'source': doc['source'],
                        'chunk_index': chunk_index,
                        'strategy': 'semantic'
                    })
                    chunk_id += 1
                    chunk_index += 1
                    current_chunk = para
                else:
                    current_chunk += "\n\n" + para if current_chunk else para
            
            if current_chunk:
                chunks.append({
                    'chunk_id': f"chunk_{chunk_id}",
                    'text': current_chunk.strip(),
                    'page': doc['page'],
                    'source': doc['source'],
                    'chunk_index': chunk_index,
                    'strategy': 'semantic'
                })
                chunk_id += 1
        
        return chunks
    
    def chunk_documents(self, documents: List[Dict], 
                       strategy: str = 'recursive') -> List[Dict]:
        """
        Main chunking method - dispatches to appropriate strategy
        
        Args:
            documents: List of document dicts
            strategy: 'fixed_size', 'recursive', or 'semantic'
        """
        if strategy == 'fixed_size':
            return self.fixed_size_chunking(documents)
        elif strategy == 'recursive':
            return self.recursive_chunking(documents)
        elif strategy == 'semantic':
            return self.semantic_chunking(documents)
        else:
            raise ValueError(f"Unknown strategy: {strategy}")