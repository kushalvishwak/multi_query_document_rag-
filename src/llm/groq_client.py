import os
from typing import List
from langchain_core.prompts import PromptTemplate
from langchain_core.messages import HumanMessage
from langchain_groq import ChatGroq


class GroqLLM:
    def __init__(self, model_name: str = 'llama-3.3-70b-versatile', api_key: str | None = None, temperature: float = 0.1, max_tokens: int = 1024):
        self.model_name = model_name
        self.api_key = api_key or os.environ.get('GROQ_API_KEY')
        if not self.api_key:
            raise ValueError('Groq API key is required. Set GROQ_API_KEY environment variable or pass api_key parameter.')
        print(f"[LLM] Initializing GroqLLM with model='{self.model_name}', temperature={temperature}, max_tokens={max_tokens}")
        self.llm = ChatGroq(
            groq_api_key=self.api_key,
            model_name=self.model_name,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        print(f"[LLM] ✓ GroqLLM ready")

    def generate_multi_queries(self, question: str, n: int = 4) -> List[str]:
        """Use LLM to generate N alternative phrasings of the question for better retrieval"""
        print(f"[LLM] Generating {n} query variations for: '{question}'")
        prompt = (
            f"You are a retrieval expert helping to find relevant information in documents.\n\n"
            f"Your task: Generate {n} alternative search queries for the original question below.\n\n"
            f"Rules:\n"
            f"- Each variation must target the SAME information but with different wording\n"
            f"- Use synonyms, domain-specific terms, and different sentence structures\n"
            f"- Include both broad and specific phrasings\n"
            f"- Think about what exact phrases might appear in the source document\n"
            f"- Do NOT add new topics or unrelated questions\n\n"
            f"Original question: {question}\n\n"
            f"Output ONLY the {n} alternative questions, one per line. No numbering, no labels, no explanation."
        )
        try:
            response = self.llm.invoke([HumanMessage(content=prompt)])
            queries = [q.strip() for q in response.content.strip().split('\n') if q.strip()]
            queries = queries[:n]
            print(f"[LLM] ✓ Generated {len(queries)} query variations:")
            for i, q in enumerate(queries):
                print(f"  [{i+1}] {q}")
            return queries
        except Exception as e:
            print(f"[LLM] ✗ Error generating query variations: {e}")
            return []

    def generate_response(self, query: str, context: str) -> str:
        print(f"[LLM] Generating response for query: '{query[:80]}...' " if len(query) > 80 else f"[LLM] Generating response for query: '{query}'")
        print(f"[LLM] Context length: {len(context)} characters")
        try:
            prompt_template = PromptTemplate(
                input_variables=['context', 'question'],
                template=(
                    "You are an expert document analyst. Your job is to answer questions based strictly on the provided document context.\n\n"
                    "CONTEXT FROM DOCUMENT:\n"
                    "---\n"
                    "{context}\n"
                    "---\n\n"
                    "QUESTION: {question}\n\n"
                    "INSTRUCTIONS:\n"
                    "1. Answer using ONLY the information present in the context above\n"
                    "2. Be specific and precise — include exact names, numbers, dates, and terms from the document\n"
                    "3. If the answer spans multiple sections, synthesize them into a coherent response\n"
                    "4. Use bullet points or numbered lists when listing multiple items\n"
                    "5. If the context does not contain enough information to answer, clearly state: 'The document does not contain information about this topic'\n"
                    "6. Do NOT make up, assume, or infer information not present in the context\n"
                    "7. Keep the answer focused and avoid repeating the question\n\n"
                    "ANSWER:"
                ),
            )
            formatted_prompt = prompt_template.format(context=context, question=query)
            print(f"[LLM] Sending request to Groq API (model={self.model_name})...")
            response = self.llm.invoke([HumanMessage(content=formatted_prompt)])
            print(f"[LLM] ✓ Response received: {len(response.content)} characters")
            return response.content
        except Exception as e:
            print(f"[LLM] ✗ Error calling Groq API: {e}")
            raise

    def summarize(self, answer: str) -> str:
        print(f"[LLM] Summarizing answer ({len(answer)} chars)...")
        try:
            prompt = (
                f"Summarize the following answer in 2 concise sentences. "
                f"Preserve all key facts, numbers, and names.\n\n"
                f"Answer:\n{answer}\n\n"
                f"Summary:"
            )
            response = self.llm.invoke([HumanMessage(content=prompt)])
            print(f"[LLM] ✓ Summary generated")
            return response.content
        except Exception as e:
            print(f"[LLM] ✗ Error during summarization: {e}")
            raise
