import streamlit as st
from sentence_transformers import SentenceTransformer
from pinecone import Pinecone
from google import genai
from dotenv import load_dotenv
import os

load_dotenv()

@st.cache_resource
def load_resources():

    embedding_model = SentenceTransformer(
        "sentence-transformers/all-MiniLM-L6-v2"
    )

    pc = Pinecone(
        api_key=os.getenv("PINECONE_API_KEY")
    )

    index = pc.Index("pdf-rag")

    gemini_client = genai.Client(
        api_key=os.getenv("GEMINI_API_KEY")
    )

    return embedding_model, index, gemini_client


embedding_model, index, gemini_client = load_resources()

st.set_page_config(
    page_title="PDF RAG Chatbot",
    page_icon="📄"
)

st.title(" ABC Company policies RAG Chatbot")
st.write("Ask questions about the ABC Company related details.")

question = st.text_input(
    "Enter your question:"
)

def retrieve_context(question):

    query_embedding = embedding_model.encode(
        question
    )

    results = index.query(
        vector=query_embedding.tolist(),
        top_k=3,
        include_metadata=True
    )

    context = "\n\n".join(
        match["metadata"]["text"]
        for match in results["matches"]
    )

    return context

def generate_answer(question, context):

    prompt = f"""
You are a helpful assistant.

Answer ONLY using the context below.

If the answer is not found,
say:
'I could not find that information in the document.'

Context:
{context}

Question:
{question}
"""

    response = gemini_client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt
    )

    return response.text

if st.button("Ask"):

    with st.spinner("Searching document..."):

        context = retrieve_context(question)

        answer = generate_answer(
            question,
            context
        )

    st.subheader("Answer")
    st.write(answer)
    
    with st.expander("Retrieved Context"):
        st.text(context)