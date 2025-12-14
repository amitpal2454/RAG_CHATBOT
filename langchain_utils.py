from typing import List, Dict, Any
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.documents import Document
from langchain_core.runnables import RunnablePassthrough, RunnableLambda

from chroma_utils import vectorstore

# ----------------------------
# Retriever
# ----------------------------
retriever = vectorstore.as_retriever(search_kwargs={"k": 2})

output_parser = StrOutputParser()

# ----------------------------
# Prompts
# ----------------------------
contextualize_q_system_prompt = (
    "Given a chat history and the latest user question "
    "which might reference context in the chat history, "
    "formulate a standalone question which can be understood "
    "without the chat history. Do NOT answer the question."
)

contextualize_q_prompt = ChatPromptTemplate.from_messages([
    ("system", contextualize_q_system_prompt),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}")
])

qa_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful AI assistant. Use the following context to answer the user's question."),
    ("system", "Context:\n{context}"),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}")
])

# ----------------------------
# Helper Functions
# ----------------------------
def format_docs(docs: List[Document]) -> str:
    return "\n\n".join(doc.page_content for doc in docs)

# ----------------------------
# RAG Chain (Python 3.13 safe)
# ----------------------------
def get_rag_chain(model: str = "gpt-4o-mini"):
    llm = ChatOpenAI(model=model)

    # 1️⃣ Standalone question generation
    question_rewriter = (
        contextualize_q_prompt
        | llm
        | StrOutputParser()
    )

    # 2️⃣ Retrieve documents
    retrieve_docs = RunnableLambda(
        lambda x: retriever.invoke(x["standalone_question"])
    )

    # 3️⃣ Final answer generation
    rag_chain = (
        {
            "standalone_question": question_rewriter,
            "chat_history": RunnablePassthrough(),
            "input": RunnablePassthrough(),
        }
        | RunnableLambda(
            lambda x: {
                "context": format_docs(retriever.invoke(x["standalone_question"])),
                "chat_history": x["chat_history"],
                "input": x["input"],
            }
        )
        | qa_prompt
        | llm
        | StrOutputParser()
    )

    return rag_chain
