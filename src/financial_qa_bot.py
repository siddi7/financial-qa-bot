import os
from typing import List, Dict, Tuple
from uuid import uuid4
import pandas as pd
from sentence_transformers import SentenceTransformer
from google import genai
from pinecone import Pinecone, ServerlessSpec
from .utils.pdf_processor import PDFProcessor

class FinancialQABot:
    def __init__(self):
        # Initialize with environment variables
        self._initialize_apis()
        self._setup_models()
        self._setup_pinecone()
        self.pdf_processor = PDFProcessor()

    def _initialize_apis(self):
        """Initialize API configurations"""
        self.gemini_api_key = os.getenv('GEMINI_API_KEY')
        self.gemini_model = os.getenv('GEMINI_MODEL')
        self.pinecone_api_key = os.getenv('PINECONE_API_KEY')

        if not all((self.gemini_api_key, self.gemini_model, self.pinecone_api_key)):
            raise ValueError("Set GEMINI_API_KEY, GEMINI_MODEL, and PINECONE_API_KEY")

        self.gemini = genai.Client(api_key=self.gemini_api_key)

    def _setup_models(self):
        """Initialize ML models"""
        self.encoder = SentenceTransformer('all-MiniLM-L6-v2')
        self.dimension = len(self.encoder.encode("test"))

    def _setup_pinecone(self):
        """Initialize Pinecone index"""
        self.pc = Pinecone(api_key=self.pinecone_api_key)
        self.index_name = "financial-qa-index"

        try:
            if self.index_name not in self.pc.list_indexes().names():
                self.pc.create_index(
                    name=self.index_name,
                    dimension=self.dimension,
                    metric="cosine",
                    spec=ServerlessSpec(cloud="aws", region="us-east-1"),
                )
            self.index = self.pc.Index(self.index_name)
        except Exception as e:
            raise RuntimeError(f"Failed to setup Pinecone index: {str(e)}")

    def process_pdf(self, file_path: str) -> Tuple[str, str | None]:
        """Process PDF and extract financial data"""
        try:
            df = self.pdf_processor.extract_data(file_path)
            if not df.empty:
                namespace = uuid4().hex
                self._index_data(df, namespace)

                summary = f"Successfully processed PDF. Found {len(df)} financial data points.\n"
                summary += "\nKey financial metrics found:\n"
                summary += df.head(5).to_string()

                return summary, namespace
            return "No financial data found in the PDF.", None
        except Exception as e:
            return f"Error processing PDF: {str(e)}", None

    def _index_data(self, df: pd.DataFrame, namespace: str, batch_size: int = 50):
        """Index financial data in batches"""
        if df.empty:
            return

        try:
            for i in range(0, len(df), batch_size):
                batch_df = df.iloc[i:i+batch_size]
                vectors_to_upsert = self._prepare_vectors(batch_df)
                self.index.upsert(vectors=vectors_to_upsert, namespace=namespace)
        except Exception as e:
            raise RuntimeError(f"Failed to index data: {str(e)}")

    def _prepare_vectors(self, df: pd.DataFrame) -> List[Dict]:
        """Prepare vectors for indexing"""
        vectors = []
        for idx, row in df.iterrows():
            context = f"{row['Item']}: ${row['Value']:,.2f}\nFull context: {row['Original_Text']}"
            embedding = self.encoder.encode(context)

            vectors.append({
                "id": str(idx),
                "values": embedding.tolist(),
                "metadata": {
                    "text": context,
                    "item": row['Item'],
                    "value": float(row['Value'])
                }
            })
        return vectors

    def answer_question(self, question: str, namespace: str | None) -> Tuple[str, str]:
        """Answer questions about financial data"""
        try:
            if namespace is None:
                return "Please upload a financial statement PDF first.", ""

            results = self._search_relevant_data(question, namespace)
            if not results.matches:
                return "No relevant financial information found.", ""

            contexts, relevant_data = self._process_search_results(results)
            answer = self._generate_answer(question, contexts)

            return answer, "Relevant Financial Data:\n" + "\n".join(relevant_data)
        except Exception as e:
            return f"Error processing question: {str(e)}", ""

    def _search_relevant_data(self, question: str, namespace: str):
        """Search for relevant data using question embedding"""
        question_embedding = self.encoder.encode(question)
        return self.index.query(
            vector=question_embedding.tolist(),
            top_k=5,
            namespace=namespace,
            include_metadata=True
        )

    def _process_search_results(self, results) -> Tuple[List[str], List[str]]:
        """Process search results into contexts and relevant data"""
        contexts = []
        relevant_data = []
        for match in results.matches:
            if match.metadata:
                contexts.append(match.metadata["text"])
                relevant_data.append(
                    f"{match.metadata['item']}: ${match.metadata['value']:,.2f}"
                )
        return contexts, relevant_data

    def _generate_answer(self, question: str, contexts: List[str]) -> str:
        """Generate answer using LLM"""
        prompt = f"""
        Based on the following financial data:
        {' '.join(contexts)}

        Question: {question}

        Please provide a clear and specific answer using the financial data provided.
        Format any monetary values with proper currency symbols and commas.
        If you cannot find the exact information, please say so clearly.
        """

        response = self.gemini.models.generate_content(model=self.gemini_model, contents=prompt)
        return response.text or "Gemini returned no answer."
