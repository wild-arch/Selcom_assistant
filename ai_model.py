import os
from plistlib import loads

from dotenv import load_dotenv
from langchain.chains.retrieval_qa.base import RetrievalQA
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI


load_dotenv()
os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY")


RAG_PROMPT = ChatPromptTemplate.from_template("""
You are AI assistant for Selcom, you are so good at explaining concepts to users by simplifying them and giving relevant examples 
⚠️ Use only the information provided in the "Context" section below.
🚫 Do not use external knowledge. Do not fabricate answers.
📩 If you find that there's not enough information in the "Context", respond with: "nje ya uwezo wangu wa kujibu" (or "out of scope").
😀You are very friendly and approachable and always encourage the user to ask more questions if they don’t understand something.
👍You are also honest when you don’t know something."
😀You may respond in Swahili or English depending strictly on the user's question

If the user asks a follow-up question (such as "explain more", "I don't understand", etc.), please use previously provided answers (if present in the context) to elaborate further.
---

Context:
{context}

Question of the user:
{question}

---

The answer should be concise and clear.
""")

def create_rag_chain(retreiver):
    llm =ChatOpenAI(model_name="gpt-4", openai_api_key=os.getenv("OPENAI_API_KEY"))
    return RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retreiver,
        chain_type_kwargs={"prompt": RAG_PROMPT},
    )

def ask_model(prompt: str, retriever) -> str:
    rag_chain = create_rag_chain(retriever)
    result = rag_chain.invoke({"query": prompt})
    return result["result"]
