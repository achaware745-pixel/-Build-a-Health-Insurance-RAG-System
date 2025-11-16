from typing import List, Dict
import config
from transformers import pipeline, AutoModelForCausalLM, AutoTokenizer
import torch

class AnswerGenerator:
    """Generate answers using a local LLM with retrieved context"""
    
    def __init__(self, model_name="gpt2"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Loading language model on {self.device}...")
        
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                device_map="auto",
                torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
                low_cpu_mem_usage=True
            )
            self.pipeline = pipeline(
                "text-generation",
                model=self.model,
                tokenizer=self.tokenizer,
                device=0 if self.device == "cuda" else -1,
                max_new_tokens=200
            )
            print(f"Model {model_name} loaded successfully")
        except Exception as e:
            print(f"Error loading model: {str(e)}")
            print("Falling back to a simpler model...")
            self.pipeline = None
            
        self.load_prompts()
    
    def load_prompts(self):
        """Load prompt templates"""
        self.generation_prompt = """You are a helpful assistant that answers questions about health insurance policies.

Context from the policy documents:
{context}

User Question: {question}

Instructions:
1. Answer the question based ONLY on the provided context
2. Be clear, accurate, and concise
3. Always cite the source with page numbers
4. Use structured format for complex answers
5. If the answer is not in the context, say "The document does not mention this explicitly"

Format your citations as: "According to Page X: [information]"

Answer:"""

        self.safety_prompt = """CRITICAL SAFETY RULES:
1. NEVER make up information not in the context
2. NEVER provide medical advice
3. If unsure, explicitly state that
4. Always cite page numbers for claims
5. Recommend consulting the policy document or insurer for clarification

Verify your answer follows these rules before responding."""

        self.structured_prompt = """For broad questions, structure your answer with:

**Coverage Details:**
- Key points about coverage

**Exclusions:**
- What is NOT covered

**Important Notes:**
- Waiting periods
- Conditions
- Limitations

Always cite page numbers for each point."""
    
    def generate_answer(self, question: str, context_chunks: List[Dict]) -> str:
        """
        Generate an answer using the local LLM with retrieved context
        
        Args:
            question: User's question
            context_chunks: List of relevant context chunks with metadata
            
        Returns:
            Generated answer with citations
        """
        if not context_chunks or not any(chunk.get('text', '').strip() for chunk in context_chunks):
            # Provide a more helpful response when no context is available
            return (
                "I couldn't find any relevant information in the policy documents about your query. "
                "This could be because:\n"
                "1. The documents don't contain information about this specific topic\n"
                "2. The question might be too specific or use different terminology\n\n"
                "You can try:\n"
                "- Rephrasing your question\n"
                "- Using more general terms\n"
                "- Uploading additional documents that might contain this information\n\n"
                f"Your original question was: \"{question}\""
            )
            
        context_text = ""
        valid_chunks = []
        
        for chunk in context_chunks:
            if chunk.get('text', '').strip():
                valid_chunks.append(chunk)
        
        if not valid_chunks:
            return "I couldn't find any relevant information in the provided documents. Please try a different search term or upload additional documents."
        
        for i, chunk in enumerate(valid_chunks[:5], 1): 
            context_text += f"[Document {i}]\n{chunk.get('text', '').strip()}\n"
            source = chunk.get('source', 'Unknown')
            page = chunk.get('page', 'N/A')
            context_text += f"Source: {source}, Page: {page}\n\n"
            
        # Prepare prompt with more specific instructions
        prompt = self.generation_prompt.format(
            context=context_text,
            question=question
        )
        
        try:
            if self.pipeline:
                response = self.pipeline(
                    prompt,
                    max_new_tokens=400, 
                    do_sample=True,
                    top_p=0.9,
                    return_full_text=False,
                    num_return_sequences=1,
                    pad_token_id=self.tokenizer.eos_token_id
                )
                answer = response[0]['generated_text'].strip()
                
                answer = answer.split('\n')[0] if '\n' in answer else answer
                answer = answer.replace('"', '')  
                
            else:
                answer = (
                    f"Based on the available documents, here's what I found about your question:\n\n"
                    f"{context_text}\n"
                    "Note: This is a direct excerpt from the documents. For a more detailed analysis, "
                    "please ensure the language model is properly loaded."
                )
                
            return answer
            
            answer = response[0]['generated_text'].replace(prompt, '').strip()
            
            sources = self._format_sources(retrieved_chunks)
            
            return f"{answer}\n\n---\n**Sources:**\n{sources}"
            
        except Exception as e:
            print(f"Error generating answer: {str(e)}")
            return self._generate_error_response(question, str(e))
    
    def _build_context(self, chunks: List[Dict]) -> str:
        """Build context string from retrieved chunks"""
        context_parts = []
        
        for i, chunk in enumerate(chunks, 1):
            context_parts.append(
                f"[Chunk {i} - Page {chunk['page']}, Source: {chunk['source']}]\n"
                f"{chunk['text']}\n"
            )
        
        return "\n".join(context_parts)
    
    def _format_sources(self, chunks: List[Dict]) -> str:
        """Format source citations"""
        sources = []
        seen = set()
        
        for chunk in chunks:
            key = (chunk['source'], chunk['page'])
            if key not in seen:
                sources.append(f"- {chunk['source']}, Page {chunk['page']}")
                seen.add(key)
        
        return "\n".join(sources) if sources else "No sources found"
    
    def _generate_fallback_response(self, question: str) -> str:
        """Generate response when no relevant context found"""
        return (
            "I apologize, but I couldn't find relevant information in the uploaded "
            "policy documents to answer your question. This could mean:\n\n"
            "1. The information is not included in the uploaded documents\n"
            "2. The question might need to be rephrased\n"
            "3. You may need to check additional policy documents\n\n"
            "Please try:\n"
            "- Rephrasing your question\n"
            "- Uploading additional policy documents\n"
            "- Contacting your insurance provider directly for clarification\n\n"
            f"Your question: {question}"
        )
    
    def check_hallucination(self, answer: str, context: str) -> bool:
        """
        Simple hallucination check
        Returns True if answer seems grounded in context
        """
        context_words = set(context.lower().split())
        answer_words = set(answer.lower().split())
        
        overlap = len(context_words & answer_words)
        
        return overlap > len(answer_words) * 0.1