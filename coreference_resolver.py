import json
from openai import OpenAI
from config import OPENAI_API_KEY


class CoreferenceResolver:
    """Class for performing coreference resolution on queries using OpenAI."""

    def __init__(self, api_key=None, model="gpt-5"):
        """
        Initialize the CoreferenceResolver class.

        Args:
            api_key (str, optional): OpenAI API key. If None, uses OPENAI_API_KEY from config.
            model (str): Model to use for coreference resolution (default: "gpt-5").
        """
        self.api_key = api_key if api_key is not None else OPENAI_API_KEY
        self.model = model
        self.client = None

    def _get_client(self):
        """Get or create OpenAI client."""
        if self.client is None:
            self.client = OpenAI(api_key=self.api_key)
        return self.client

    def resolve(self, query, chat_history):
        """
        Perform coreference resolution on a query based on chat history.

        Replaces pronouns or referring expressions in the user's query with explicit
        objects from the chat history to generate a complete, standalone question.

        Args:
            query (str): The user's query that may contain pronouns or referring expressions.
            chat_history (str): The chat history between the user and assistant.

        Returns:
            list: List containing the resolved query (usually a single element list).
        """
        prompt = f'''Objective: Perform coreference resolution based on the provided history between the user and the knowledge base assistant, replacing pronouns or referring expressions in the user's latest query with explicit objects from the history to generate a complete, standalone question.

Instructions:
- Replace the referring expressions/pronouns in the user's query with the specific content from the history to generate a standalone question.

Output in JSON format
{{"query":["Complete question after coreference resolution"]}}

Here are some examples

----------
History:
['user': What is Milvus?
'assistant': Milvus is a vector database]
User Query: How to use it?

Output JSON: {{"query":["How to use Milvus?"]}}
----------
History:
['user': What is PyTorch?
'assistant': PyTorch is an open-source machine learning library for Python. It provides a flexible and efficient framework for building and training deep neural networks.
'user': What is TensorFlow?
'assistant': TensorFlow is an open-source machine learning framework. It provides a comprehensive suite of tools, libraries, and resources for building and deploying machine learning models.]
User Query: What is the difference between them?

Output JSON: {{"query":["What is the difference between PyTorch and TensorFlow?"]}}
----------
History:
['user': Which cities are in Sichuan?
'assistant': 1. Chengdu. 2. Mianyang. 3. Ziyang.]
User Query: Introduce the second one

Output JSON: {{"query":["Introduce Mianyang"]}}
----------
History:
{chat_history}
User Query: {query}

Output JSON:
'''

        try:
            client = self._get_client()
            response = client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are an intelligent AI assistant, specializing in coreference resolution and outputting in JSON format."},
                    {"role": "user", "content": prompt}
                ],
                response_format={"type": "json_object"}
            )
            result = response.choices[0].message.content
            parsed_result = json.loads(result)
            return parsed_result.get("query")
        except Exception as e:
            print(f"Error calling OpenAI API: {e}")
            return []

