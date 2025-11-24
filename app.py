"""import os
from dotenv import load_dotenv
import streamlit as st
from PyPDF2 import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate

def main():
    load_dotenv()
    st.set_page_config(page_title="Ask your PDF")
    st.header("Ask your PDF👉")
    pdf = st.file_uploader("Upload your PDF", type="pdf")

    if pdf:
        pdf_reader = PdfReader(pdf)
        text = ""
        for page in pdf_reader.pages:
            text += page.extract_text()

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size = 1000,
            chunk_overlap = 200
        )

        chunks = text_splitter.split_text(text)

        embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-mpnet-base-v2")
        vector_db = FAISS.from_texts(chunks, embeddings)
        st.success("PDF processed successfully.")


        user_question = st.text_input("Ask a question about PDF")
        if user_question:
            docs = vector_db.similarity_search(user_question,k=4)
            context = "\n".join([d.page_content for d in docs])

            llm = ChatGoogleGenerativeAI(
                model="models/gemini-flash-latest",
                temperature=0.1
            )

            prompt = ChatPromptTemplate.from_messages([
                ("system", "You are a helpful assistant that answers questions using the provided context."),
                ("human", "Context:\n{context}\n\nQuestion: {question}")
            ])

            chain = prompt | llm

            answer = chain.invoke({
                "context": context,
                "question": user_question
            })

            output = answer.content

            def extract_text(content):
                if isinstance(content, str):
                    return content

                if isinstance(content, list):
                    for part in content:
                        if isinstance(part, dict) and part.get("type") == "text":
                            return part.get("text")

                return str(content)

            st.write(extract_text(output))





if __name__ == '__main__':
    main()"""

import streamlit as st
from dotenv import load_dotenv

from processing.pdf_reader import extract_text_from_pdf
from processing.text_splitter import split_text
from processing.embeddings import build_vector_db
from processing.llm import build_chain

def main():
    load_dotenv()
    st.set_page_config(page_title="Ask your PDF")
    st.header("Ask your PDF")

    pdf = st.file_uploader("Upload your PDF", type="pdf")

    if pdf:
        text = extract_text_from_pdf(pdf)
        chunks = split_text(text)
        db = build_vector_db(chunks)

        st.success("PDF processed successfully")

        question = st.text_input("Ask your question")
        if question:
            docs = db.similarity_search(question, k=4)
            context = "\n".join([d.page_content for d in docs])

            chain = build_chain()
            answer = chain.invoke({"context": context, "question": question})

            st.write(answer.content)

if __name__ == "__main__":
    main()
