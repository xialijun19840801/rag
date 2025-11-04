import json
from difflib import SequenceMatcher
from openai import OpenAI
from config import OPENAI_API_KEY


class QueryFusion:
    """Class for query regeneration, fusion, and decomposition using OpenAI."""

    def __init__(self, api_key=None, model_fusion="gpt-5-nano", model_decomposition="gpt-5"):
        """
        Initialize the QueryFusion class.

        Args:
            api_key (str, optional): OpenAI API key. If None, uses OPENAI_API_KEY from config.
            model_fusion (str): Model to use for RAG fusion (default: "gpt-5-nano").
            model_decomposition (str): Model to use for query decomposition (default: "gpt-5").
        """
        self.api_key = api_key if api_key is not None else OPENAI_API_KEY
        self.model_fusion = model_fusion
        self.model_decomposition = model_decomposition
        self.client = None

    def _get_client(self):
        """Get or create OpenAI client."""
        if self.client is None:
            self.client = OpenAI(api_key=self.api_key)
        return self.client

    def _rag_fusion(self, query):
        """
        Generate multiple query variations using RAG fusion.

        Args:
            query (str): The original search query.

        Returns:
            list: List of query variations.
        """
        prompt = f'''Please rewrite the user's query into three different queries. These rewritten queries should cover different aspects or perspectives of the original query as much as possible, in order to retrieve more comprehensive related information. Make sure that each rewritten query is still relevant to the original query, but differs in content.

Output in JSON format:
{{
    "rag_fusion":["query1","query2","query3"]
}}

Search Query: {query}
'''
        # Call OpenAI ChatGPT 4o nano to generate query variations

        try:
            client = self._get_client()
            response = client.chat.completions.create(
                model=self.model_fusion,
                messages=[
                    {"role": "system", "content": "you are a helpful assistant that can generate two different queries based on the user's query"},
                    {"role": "user", "content": prompt}
                ],
                response_format={"type": "json_object"}
            )

            result = response.choices[0].message.content
            parsed_result = json.loads(result)
            result = parsed_result.get("rag_fusion", [])
            print('result: ', result)
            return result

        except Exception as e:
            print(f"Error calling OpenAI API: {e}")
            return []

    def _query_decomposition(self, query):
        """
        Decompose a query into sub-queries if needed.

        Args:
            query (str): The original query to decompose.

        Returns:
            list: List of sub-queries, or empty list if decomposition not needed.
        """
        prompt = f''' 
Objective:
Analyze the user's question and determine whether it should be split into sub-questions to improve the accuracy of information retrieval.
If splitting is needed, provide a list of the sub-questions; if not, return the original question as is.

Explanation:

The user's question may be vague or contain multiple concepts, making it difficult to answer directly.

To improve the quality and relevance of knowledge base retrieval, it is necessary to evaluate whether the question should be decomposed into more specific sub-questions.

Determine whether splitting is needed based on the complexity and breadth of the question:

If the question involves multiple aspects (e.g., comparing multiple entities or containing multiple independent steps), it should be split into sub-questions.

If the question is already focused and clear, splitting is not required.

The output must be in JSON format. Output only JSON, with no explanation.

Output format:

{{
  "query": ["sub-question 1", "sub-question 2", ...]
}}


Example 1
User question: "What are the differences in personality between Lin Chong, Guan Yu, and Sun Wukong?"
Reasoning: The question involves comparing multiple entities, so each entity's personality should be examined separately.
Output:

{{
  "query": ["What is Lin Chong's personality?", "What is Guan Yu's personality?", "What is Sun Wukong's personality?"]
}}


Example 2
User question: "Which former OpenAI employees have founded their own companies?"
Reasoning: To answer, we need to first identify former employees, then determine who started companies—multiple steps are involved.
Output:

{{
  "query": ["Who are the former employees of OpenAI?", "Who has founded their own company?"]
}}


Example 3
User question: "Find environmentally friendly electric cars with over 300 miles of range under $40,000."
Reasoning: The question contains multiple conditions, so splitting into specific sub-questions improves retrieval accuracy.
Output:

{{
  "query": ["Which cars are environmentally friendly electric vehicles?", "Which electric vehicles have a range of over 300 miles?", "Which electric vehicles are priced under $40,000?"]
}}


Example 4
User question: "How to design a smart home system and monitor device status in real time?"
Reasoning: The question includes two independent aspects (system design and real-time monitoring), so splitting is needed.
Output:

{{
  "query": ["How to design a smart home system?", "How to monitor the device status of a smart home system in real time?"]
}}


Example 5
User question: "What is the impact of Covid on the economy?"
Reasoning: The question is focused and clear; no splitting is required.
Output:

{{
  "query": []
}}


Example 6
User question: "What is the difference between LangChain and LangGraph?"
Reasoning: The question involves a comparison; it can be split into separate definitions for better retrieval.
Output:

{{
  "query": ["What is LangChain?", "What is LangGraph?"]
}}

User question splitted into sub-questions: "{query}"

'''
        try:
            client = self._get_client()
            response = client.chat.completions.create(
                model=self.model_decomposition,
                messages=[
                    {"role": "system", "content": "You are an intelligent AI assistant, specializing in query decomposition and outputting in JSON format."},
                    {"role": "user", "content": prompt}
                ],
                response_format={"type": "json_object"},
            )
            result = response.choices[0].message.content
            parsed_result = json.loads(result)
            return parsed_result.get("query")
        except Exception as e:
            print(f"Error calling OpenAI API: {e}")
            return []

    def generate_query_variations(self, query, similarity_threshold=0.8):
        """
        Generate query variations by combining results from query decomposition and RAG fusion.

        This method calls both _query_decomposition and _rag_fusion, then combines their results.
        The original query is also included in the result list.
        Uses SequenceMatcher to filter out queries that are too similar or duplicate.

        Args:
            query (str): The original search query.
            similarity_threshold (float): Threshold for similarity (0.0-1.0). 
                                         Queries with similarity above this will be filtered out.
                                         Default: 0.8 (80% similar).

        Returns:
            list: Combined list of unique query variations, including:
                - Original query (first in the list)
                - Sub-queries from decomposition (if any)
                - Query variations from RAG fusion (if any)
        """
        # Get sub-queries from decomposition
        sub_queries = self._query_decomposition(query)

        # Get query variations from RAG fusion
        fusion_queries = self._rag_fusion(query)

        # Combine all queries: original query first, then sub-queries, then fusion queries
        all_queries = [query]  # Start with original query

        # Add sub-queries if any were generated
        if sub_queries:
            all_queries.extend(sub_queries)

        # Add fusion queries if any were generated
        if fusion_queries:
            all_queries.extend(fusion_queries)

        # Filter out empty queries
        all_queries = [q for q in all_queries if q and q.strip()]

        # Remove duplicates and similar queries using SequenceMatcher
        unique_queries = []
        for current_query in all_queries:
            current_query = current_query.strip()
            is_similar = False

            # Check if current query is too similar to any already added query
            for existing_query in unique_queries:
                similarity = SequenceMatcher(None, current_query.lower(), existing_query.lower()).ratio()
                if similarity >= similarity_threshold:
                    is_similar = True
                    break

            # Only add if not similar to any existing query
            if not is_similar:
                unique_queries.append(current_query)

        return unique_queries
