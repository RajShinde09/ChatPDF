from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from utils.usage_logger import UsageLogger

def build_llm():
    return ChatGoogleGenerativeAI(
        model="models/gemini-2.5-flash",
        temperature=0.1,
        callbacks=[UsageLogger()]
    )

def build_chain():
    prompt = ChatPromptTemplate.from_messages([
        ("system", "Use context to answer the user's question."),
        ("human", "Context:\n{context}\n\nQuestion: {question}")
    ])
    llm = build_llm()
    return prompt | llm
