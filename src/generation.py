from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
import os
from langchain_core.messages import HumanMessage, AIMessage
from src.config import PROJECT_ROOT

load_dotenv(PROJECT_ROOT/".env")


class GenLLM:
    def __init__(self, model_name: str = "gemini-3-flash-preview", api_key: str | None = None):

        self.model_name = model_name
        self.api_key = api_key or os.getenv("GEMINI_API_KEY")

        if not self.api_key:
            raise RuntimeError("No API key found...")

        self.llm = ChatGoogleGenerativeAI(
            model=self.model_name,
            google_api_key = self.api_key,
            temperature=0.1,
            max_output_tokens=3000,
        )

        print(f"{self.model_name} initialized")

    def generate_response(self, query: str, retrieved_doc: list[dict], history=None):
        if not retrieved_doc:
            return {
                "answer" : "I don't have relevant information about that in these documents.",
                "sources" : [],
                "retrieved_count" : 0,
                }

        context = "\n\n".join(
            f"{doc['metadata']['source_file']}, page {doc['metadata'].get('page')} \n\n {doc['document']}" for doc in retrieved_doc
            )

        prompt = f"""Answer the question using only the context below.
If the context does not contain the answer, say so — do not use outside knowledge.
Cite the source and page for each claim.

        
context:
{context}
        
Question: {query}
"""


        # message = [HumanMessage(content=prompt)]
        # response = self.llm.invoke(message)
        messages = []
        for turn in (history or [])[-6:]:
            cls = HumanMessage if turn["role"] == "user" else AIMessage
            messages.append(cls(content=turn["content"]))
        messages.append(HumanMessage(content=prompt))

        response = self.llm.invoke(messages)


        # return response.content

        content = response.content
        if isinstance(content, list):
            content = "".join(b.get("text", "") for b in content if b.get("type") == "text")
        return {
            "answer": content,
            "sources": [
                {
                    "file": d["metadata"]["source_file"],
                    "page": d["metadata"].get("page"),
                    "score": round(d["similarity_score"], 3),
                    "text": d["document"]
                }
                for d in retrieved_doc
            ],
            "retrieved_count": len(retrieved_doc),
        }

    def condense(self, history : list[dict], follow_up : str) -> str:
        turns = "\n".join(f"{t['role']}: {t['content'][:300]}" for t in history[-4:])
        prompt = f"""Given the conversation below, rewrite the follow-up as a standalone question that makes sense without the conversation. Keep it short. Output only the question.

Conversation:
{turns}

Follow-up: {follow_up}

Standalone question:"""

        response = self.llm.invoke([HumanMessage(content=prompt)])
        content = response.content
        if isinstance(content, list):
            content = "".join(b.get('text', "") for b in content if b.get("type", "") == 'text')
        return content.strip()

    def stream_response(self, query: str, retrieved_doc: list[dict], history=None):
        if not retrieved_doc:
            yield "I don't have relevant information about that in these documents."
            return

        context = "\n\n".join(
        f"{doc['metadata']['source_file']}, page {doc['metadata'].get('page')} \n\n {doc['document']}" for doc in retrieved_doc
        )

        prompt = f"""Answer the question using only the context below.
If the context does not contain the answer, say so — do not use outside knowledge.
Cite the source and page for each claim.

        
context:
{context}
        
Question: {query}
"""

        messages = []
        for turn in (history or [])[-6:]:
            cls = HumanMessage if turn["role"] == "user" else AIMessage
            messages.append(cls(content=turn["content"]))
        messages.append(HumanMessage(content=prompt))

        for chunk in self.llm.stream(messages):
            content = chunk.content
            if isinstance(content, list):
                content = "".join(b.get("text", "") for b in content if b.get("type") == "text")
            if content:
                yield content


        