from sentence_transformers import SentenceTransformer
from pinecone import Pinecone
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

query = "Who is the HR manager?"

query_embedding = model.encode(query)

results = index.query(
    vector=query_embedding.tolist(),
    top_k=3,
    include_metadata=True
)

for match in results["matches"]:
    print(f"\nScore: {match['score']}")
    print(match["metadata"]["text"])