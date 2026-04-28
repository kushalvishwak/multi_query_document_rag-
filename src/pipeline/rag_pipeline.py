from typing import Any, Dict, List
from src.retrieval.retriever import RAGRetriever
from src.llm.groq_client import GroqLLM


class SimpleRAGPipeline:
    def __init__(self, retriever: RAGRetriever, llm: GroqLLM):
        self.retriever = retriever
        self.llm = llm

    def query(self, question: str, top_k: int = 5, min_score: float = 0.0) -> Dict[str, Any]:
        print(f"\n{'='*50}")
        print(f"[Pipeline] Question: '{question}'")

        # Step 1: Generate multiple query variations using LLM
        print(f"[Pipeline] Step 1: Generating query variations...")
        sub_queries = self.llm.generate_multi_queries(question, n=4)
        all_queries = [question] + sub_queries
        print(f"[Pipeline] Total queries to retrieve: {len(all_queries)}")

        # Step 2: Retrieve docs for all query variations
        print(f"[Pipeline] Step 2: Running multi-query retrieval...")
        results = self.retriever.multi_retrieve(all_queries, top_k=top_k, score_threshold=min_score)

        if not results:
            print(f"[Pipeline] No results found after multi-query retrieval")
            return {
                'answer': 'No relevant context found to answer the question.',
                'sources': [],
                'confidence': 0.0,
                'context': '',
            }

        # Step 3: Build context and generate answer
        print(f"[Pipeline] Step 3: Building context from {len(results)} unique chunks...")
        context = '\n\n'.join([doc['content'] for doc in results])
        sources = [{
            'source': doc['metadata'].get('source_file', doc['metadata'].get('source', 'unknown')),
            'page': doc['metadata'].get('page', 'unknown'),
            'score': doc['similarity_score'],
            'preview': doc['content'][:300] + '...',
        } for doc in results]
        confidence = max(doc['similarity_score'] for doc in results)

        print(f"[Pipeline] Step 4: Generating LLM response...")
        answer = self.llm.generate_response(question, context)

        print(f"[Pipeline] ✓ Done! Confidence={confidence:.4f}, Sources={len(sources)}")
        print(f"{'='*50}\n")
        return {
            'answer': answer,
            'sources': sources,
            'confidence': confidence,
            'context': context,
        }


class AdvancedRAGPipeline:
    def __init__(self, retriever: RAGRetriever, llm: GroqLLM):
        self.retriever = retriever
        self.llm = llm
        self.history: List[Dict[str, Any]] = []

    def query(self, question: str, top_k: int = 5, min_score: float = 0.2, summarize: bool = False) -> Dict[str, Any]:
        results = self.retriever.retrieve(question, top_k=top_k, score_threshold=min_score)
        if not results:
            answer = 'No relevant context found.'
            sources = []
            context = ''
        else:
            context = '\n\n'.join([doc['content'] for doc in results])
            sources = [{
                'source': doc['metadata'].get('source_file', doc['metadata'].get('source', 'unknown')),
                'page': doc['metadata'].get('page', 'unknown'),
                'score': doc['similarity_score'],
                'preview': doc['content'][:120] + '...',
            } for doc in results]
            answer = self.llm.generate_response(question, context)

        citations = [f"[{i+1}] {src['source']} (page {src['page']})" for i, src in enumerate(sources)]
        answer_with_citations = answer + ('\n\nCitations:\n' + '\n'.join(citations) if citations else '')
        summary = self.llm.summarize(answer) if summarize and answer and answer != 'No relevant context found.' else None

        self.history.append({
            'question': question,
            'answer': answer,
            'sources': sources,
            'summary': summary,
        })

        return {
            'question': question,
            'answer': answer_with_citations,
            'sources': sources,
            'summary': summary,
            'history': self.history,
            'context': context,
        }
