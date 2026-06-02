from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

from pinecone import Pinecone
from dotenv import load_dotenv
import os

# -------------------------
# Read PDF
# -------------------------

reader = PdfReader("ABC.pdf")

text = ""

for page in reader.pages:
    text += page.extract_text() + "\n"

# -------------------------
# Create Chunks
# -------------------------

splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)

chunks = splitter.split_text(text)

print(f"Total Chunks: {len(chunks)}")

# -------------------------
# Generate Embeddings
# -------------------------

print("\nLoading embedding model...")

model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

print("Generating embeddings...")

embeddings = model.encode(chunks)

# -------------------------
# Results
# -------------------------

print(f"\nNumber of embeddings: {len(embeddings)}")
print(f"Embedding dimensions: {len(embeddings[0])}")

print("\nFirst chunk:")
print(chunks[0])

print("\nFirst 10 values of embedding:")
print(embeddings[0][:10])


load_dotenv()

pc = Pinecone(
    api_key=os.getenv("PINECONE_API_KEY")
)

index = pc.Index("pdf-rag")

vectors = []

for i, chunk in enumerate(chunks):
    vectors.append(
        {
            "id": str(i),
            "values": embeddings[i].tolist(),
            "metadata": {
                "text": chunk
            }
        }
    )
    
    index.upsert(vectors=vectors)

print("Upload Complete!")