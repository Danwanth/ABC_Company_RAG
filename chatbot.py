from sentence_transformers import SentenceTransformer
from pinecone import Pinecone
from google import genai
from dotenv import load_dotenv
import os

load_dotenv()

model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

pc = Pinecone(
    api_key=os.getenv("PINECONE_API_KEY")
)

index = pc.Index("pdf-rag")

client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)

query = input("Ask a question: ")

query_embedding = model.encode(query)

results = index.query(
    vector=query_embedding.tolist(),
    top_k=3,
    include_metadata=True
)

context = "\n\n".join(
    match["metadata"]["text"]
    for match in results["matches"]
)

prompt = f"""
You are a helpful assistant.

Answer ONLY using the provided context.

If the answer is not present in the context,
say:

"I could not find that information in the document."

Context:
{context}

Question:
{query}
"""

response = client.models.generate_content(
    model="gemini-2.5-flash",
    contents=prompt
)

print("\nAnswer:\n")
print(response.text)