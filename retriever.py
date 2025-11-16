from typing import List, Dict
from src.embeddings import LocalEmbeddings
from src.vector_store import PineconeVectorStore
import config

class Retriever:
    """Handles query processing and retrieval"""
    
    def __init__(self):
        self.embedder = LocalEmbeddings()
        self.vector_store = PineconeVectorStore()
        self.retrieval_prompt_template = """Reformulate this question to be more specific for searching a health insurance policy document:

Original Question: {question}

Reformulated Search Query:"""
    
    def enhance_query(self, query: str) -> str:
        """
        Enhance the query for better retrieval
        Only adds insurance context if the query appears to be insurance-related
        """
        query = query.strip().lower()
        
        insurance_terms = [
            'insurance', 'policy', 'coverage', 'claim', 'premium',
            'health', 'medical', 'hospital', 'doctor', 'treatment',
            'benefit', 'deductible', 'copay', 'coinsurance', 'hmo',
            'ppo', 'medicare', 'medicaid', 'provider', 'network'
        ]
        
        is_insurance_query = any(term in query for term in insurance_terms)
        
        if is_insurance_query and not any(term in query for term in ['insurance', 'policy', 'coverage']):
            enhanced = f"{query} insurance policy coverage"
            print(f"Enhanced insurance query: {enhanced}")
            return enhanced
            
        print(f"Original query (no enhancement): {query}")
        return query
    
    def retrieve(self, query: str, 
                top_k: int = config.TOP_K_RESULTS,
                enhance: bool = True) -> List[Dict]:
        """
        Main retrieval method with improved handling of no-results cases
        
        Args:
            query: User's question
            top_k: Number of chunks to retrieve
            enhance: Whether to enhance query before retrieval
        
        Returns:
            List of retrieved chunks with metadata
        """
        original_query = query.strip()
        search_query = self.enhance_query(original_query) if enhance else original_query
        print(f"\n--- New Query ---")
        print(f"Original query: {original_query}")
        print(f"Searching with query: {search_query}")
        
        query_embedding = self.embedder.generate_query_embedding(search_query)
        if not query_embedding:
            print("Error: Failed to generate query embedding")
            return []
            
        print(f"Generated query embedding of length: {len(query_embedding)}")
        
        try:
            results = self.vector_store.search(query_embedding, top_k=top_k)
            print(f"Initial search returned {len(results)} results")
            
            if not results and enhance and search_query != original_query:
                print("No results with enhanced query. Trying with original query...")
                query_embedding = self.embedder.generate_query_embedding(original_query)
                if query_embedding:
                    results = self.vector_store.search(query_embedding, top_k=top_k)
                    print(f"Found {len(results)} results with original query")
            
            threshold = config.SIMILARITY_THRESHOLD
            if not results:
                print("No results found. Lowering similarity threshold...")
                threshold = max(0.1, threshold - 0.3)  
                results = self.vector_store.search(query_embedding, top_k=top_k * 2)
            
            filtered_results = [
                r for r in results 
                if r.get('score', 0) >= threshold
            ]
            
            filtered_results.sort(key=lambda x: x.get('score', 0), reverse=True)
            
            if filtered_results:
                print(f"Found {len(filtered_results)} relevant chunks (threshold: {threshold:.2f})")
                print(f"Top result score: {filtered_results[0].get('score', 0):.4f}")
            else:
                print("No relevant results found after all search attempts")
                if results:
                    print(f"Returning top {min(3, len(results))} results below threshold")
                    return results[:3]
            
            return filtered_results
            
        except Exception as e:
            print(f"Error during retrieval: {str(e)}")
            import traceback
            traceback.print_exc()
            return []
    
    def retrieve_with_reranking(self, query: str, 
                               top_k: int = config.TOP_K_RESULTS) -> List[Dict]:
        """
        Retrieve and rerank results for better relevance
        
        Simple reranking based on:
        1. Similarity score
        2. Query keyword presence
        3. Chunk length (prefer substantial chunks)
        """
        results = self.retrieve(query, top_k=top_k * 2)  
        
        query_keywords = set(query.lower().split())
        
        for result in results:
            text_words = set(result['text'].lower().split())
            keyword_overlap = len(query_keywords & text_words)
            
            text_len = len(result['text'])
            length_score = 1.0 if 200 <= text_len <= 1000 else 0.5
            
            result['rerank_score'] = (
                result['score'] * 0.6 +  
                (keyword_overlap / len(query_keywords)) * 0.3 +  
                length_score * 0.1  
            )
        
        results.sort(key=lambda x: x['rerank_score'], reverse=True)
        
        return results[:top_k]