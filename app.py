import os
from dotenv import load_dotenv
import streamlit as st

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq

load_dotenv()

st.title("RAG Chatbot with Groq + Llama")

# chat memory
if "chat_history" not in st.session_state:
    st.session_state.chat_history=[]


uploaded_files=st.file_uploader(
    "Upload PDFs",
    type=["pdf"],
    accept_multiple_files=True
)


if uploaded_files:

    docs=[]

    for file in uploaded_files:

        filepath=f"uploads/{file.name}"

        with open(filepath,"wb") as f:
            f.write(file.getbuffer())

        try:

            loader=PyPDFLoader(filepath)
            pdf_docs=loader.load()

            docs.extend(pdf_docs)

        except Exception as e:

            st.warning(
                f"Cannot read {file.name}"
            )


    if len(docs)==0:

        st.error(
            "No readable content"
        )

        st.stop()



    splitter=RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100
    )

    chunks=splitter.split_documents(docs)



    embeddings=HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )



    vectorstore=FAISS.from_documents(
        chunks,
        embeddings
    )


    retriever=vectorstore.as_retriever(
        search_kwargs={"k":3}
    )



    llm=ChatGroq(
        model_name="llama-3.1-8b-instant"
    )



    question=st.text_input(
        "Ask question"
    )



    if question:

        docs = retriever.invoke(question)


        context="\n".join(
            [d.page_content for d in docs]
        )



        prompt=f"""

Answer only from the provided context.

If answer does not exist say:

"I don't know based on uploaded documents"

Context:

{context}

Question:

{question}

"""


        response=llm.invoke(prompt)



        st.write("### Answer")

        st.write(
            response.content
        )



        st.session_state.chat_history.append(
            {
                "question":question,
                "answer":response.content
            }
        )



        st.write(
            "### Citations"
        )


        for d in docs:

            st.write(
                f"""
Source:
{d.metadata.get('source')}

Page:
{d.metadata.get('page',0)+1}

Chunk:
{d.page_content[:150]}
"""
            )



if st.button(
    "Clear Conversation"
):

    st.session_state.chat_history=[]

    st.success(
        "Conversation cleared"
    )