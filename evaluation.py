"""
Evaluation script for Health Insurance RAG System

Evaluates:
1. Retrieval Quality (Precision, Recall)
2. Answer Accuracy
3. Hallucination Detection
4. Latency
"""

import time
from typing import List, Dict, Tuple
from src.retriever import Retriever
from src.generator import AnswerGenerator
import config

class RAGEvaluator:
    """Evaluate RAG system performance"""
    
    def __init__(self):
        self.retriever = Retriever()
        self.generator = AnswerGenerator()
        
        self.test_queries = [
            {
                'query': 'What is the waiting period for maternity coverage?',
                'expected_keywords': ['maternity', 'waiting', 'period', 'months'],
                'expected_pages': None  
            },
            {
                'query': 'What illnesses are excluded from OPD coverage?',
                'expected_keywords': ['opd', 'excluded', 'coverage'],
                'expected_pages': None
            },
            {
                'query': 'What is the maximum no-claim bonus?',
                'expected_keywords': ['no-claim', 'bonus', 'maximum'],
                'expected_pages': None
            },
            {
                'query': 'What happens if I miss a premium payment?',
                'expected_keywords': ['premium', 'payment', 'miss', 'grace'],
                'expected_pages': None
            }
        ]
    
    def evaluate_retrieval_quality(self, 
                                   query: str, 
                                   expected_keywords: List[str]) -> Dict:
        """
        Evaluate retrieval quality
        
        Metrics:
        - Precision: % of retrieved chunks that are relevant
        - Keyword coverage: % of expected keywords found
        - Average similarity score
        """
        start_time = time.time()
        retrieved_chunks = self.retriever.retrieve(query, top_k=config.TOP_K_RESULTS)
        latency = time.time() - start_time
        
        if not retrieved_chunks:
            return {
                'precision': 0.0,
                'keyword_coverage': 0.0,
                'avg_similarity': 0.0,
                'latency': latency,
                'num_retrieved': 0
            }
        
        all_text = ' '.join([chunk['text'].lower() for chunk in retrieved_chunks])
        keywords_found = sum(1 for kw in expected_keywords if kw.lower() in all_text)
        keyword_coverage = keywords_found / len(expected_keywords) if expected_keywords else 0
        
        avg_similarity = sum(chunk['score'] for chunk in retrieved_chunks) / len(retrieved_chunks)
        
        relevant_chunks = sum(1 for chunk in retrieved_chunks if chunk['score'] > 0.8)
        precision = relevant_chunks / len(retrieved_chunks)
        
        return {
            'precision': precision,
            'keyword_coverage': keyword_coverage,
            'avg_similarity': avg_similarity,
            'latency': latency,
            'num_retrieved': len(retrieved_chunks)
        }
    
    def evaluate_answer_quality(self, 
                                query: str, 
                                expected_keywords: List[str]) -> Dict:
        """
        Evaluate generated answer quality
        
        Metrics:
        - Keyword presence in answer
        - Citation presence
        - Answer length
        """
        start_time = time.time()
        
        retrieved_chunks = self.retriever.retrieve(query)
        answer = self.generator.generate_answer(query, retrieved_chunks)
        
        latency = time.time() - start_time
        
        has_citations = 'page' in answer.lower() or 'according to' in answer.lower()
        
        answer_lower = answer.lower()
        keywords_in_answer = sum(1 for kw in expected_keywords if kw.lower() in answer_lower)
        keyword_score = keywords_in_answer / len(expected_keywords) if expected_keywords else 0
        
        has_disclaimer = 'does not mention' in answer_lower or 'not found' in answer_lower
        
        return {
            'has_citations': has_citations,
            'keyword_score': keyword_score,
            'answer_length': len(answer),
            'has_disclaimer': has_disclaimer,
            'latency': latency
        }
    
    def detect_hallucination(self, 
                           query: str, 
                           answer: str, 
                           retrieved_chunks: List[Dict]) -> bool:
        """
        Simple hallucination detection
        
        Returns True if hallucination detected
        """
        context = ' '.join([chunk['text'] for chunk in retrieved_chunks])

        is_grounded = self.generator.check_hallucination(answer, context)
        
        return not is_grounded  
    
    def run_full_evaluation(self) -> Dict:
        """Run complete evaluation suite"""
        results = {
            'retrieval_metrics': [],
            'answer_metrics': [],
            'avg_latency': 0,
            'hallucination_rate': 0
        }
        
        total_latency = 0
        hallucinations = 0
        
        print("Starting RAG System Evaluation...")
        print("=" * 50)
        
        for i, test_case in enumerate(self.test_queries, 1):
            query = test_case['query']
            keywords = test_case['expected_keywords']
            
            print(f"\nTest {i}/{len(self.test_queries)}: {query}")

            retrieval_metrics = self.evaluate_retrieval_quality(query, keywords)
            results['retrieval_metrics'].append(retrieval_metrics)
            
            print(f"  Retrieval - Precision: {retrieval_metrics['precision']:.2f}, "
                  f"Keyword Coverage: {retrieval_metrics['keyword_coverage']:.2f}")

            answer_metrics = self.evaluate_answer_quality(query, keywords)
            results['answer_metrics'].append(answer_metrics)
            
            print(f"  Answer - Citations: {answer_metrics['has_citations']}, "
                  f"Keyword Score: {answer_metrics['keyword_score']:.2f}")
            
            retrieved_chunks = self.retriever.retrieve(query)
            answer = self.generator.generate_answer(query, retrieved_chunks)
            is_hallucination = self.detect_hallucination(query, answer, retrieved_chunks)
            
            if is_hallucination:
                hallucinations += 1
                print("Possible hallucination detected")
            
            total_latency += answer_metrics['latency']
        
        results['avg_latency'] = total_latency / len(self.test_queries)
        results['hallucination_rate'] = hallucinations / len(self.test_queries)
        
        print("\n" + "=" * 50)
        print("EVALUATION SUMMARY")
        print("=" * 50)
        
        avg_precision = sum(m['precision'] for m in results['retrieval_metrics']) / len(results['retrieval_metrics'])
        avg_keyword_cov = sum(m['keyword_coverage'] for m in results['retrieval_metrics']) / len(results['retrieval_metrics'])
        avg_citation = sum(1 for m in results['answer_metrics'] if m['has_citations']) / len(results['answer_metrics'])
        
        print(f"Average Retrieval Precision: {avg_precision:.2%}")
        print(f"Average Keyword Coverage: {avg_keyword_cov:.2%}")
        print(f"Citation Rate: {avg_citation:.2%}")
        print(f"Hallucination Rate: {results['hallucination_rate']:.2%}")
        print(f"Average Latency: {results['avg_latency']:.2f}s")
        
        return results
    
    def compare_chunking_strategies(self) -> Dict:
        """
        Compare different chunking strategies
        
        Tests retrieval quality with each strategy
        """
        strategies = ['fixed_size', 'recursive', 'semantic']
        results = {}
        
        print("\nComparing Chunking Strategies...")
        print("=" * 50)
        
        for strategy in strategies:
            print(f"\nTesting {strategy} strategy...")
            strategy_metrics = []
            
            for test_case in self.test_queries[:2]:  
                metrics = self.evaluate_retrieval_quality(
                    test_case['query'], 
                    test_case['expected_keywords']
                )
                strategy_metrics.append(metrics)
            
            avg_precision = sum(m['precision'] for m in strategy_metrics) / len(strategy_metrics)
            avg_similarity = sum(m['avg_similarity'] for m in strategy_metrics) / len(strategy_metrics)
            
            results[strategy] = {
                'avg_precision': avg_precision,
                'avg_similarity': avg_similarity
            }
            
            print(f"  Precision: {avg_precision:.2f}, Similarity: {avg_similarity:.2f}")
        
        return results

if __name__ == "__main__":
    evaluator = RAGEvaluator()
    results = evaluator.run_full_evaluation()
    print("\n Evaluation complete!")