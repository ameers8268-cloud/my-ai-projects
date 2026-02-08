"""RAG chain: combine retrieval with HuggingFace local LLM generation."""

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_huggingface import HuggingFacePipeline

from rag.config import Config
from rag.vector_store import VectorStore

PROMPT_TEMPLATE = """\
Use the following context to answer the question. If the context does not contain \
enough information, say "I don't have enough information to answer that."

Context:
{context}

Question: {question}

Answer:"""


class RAGChain:
    """Retrieval-augmented generation chain using a local HuggingFace model."""

    def __init__(self, vector_store: VectorStore, model: str | None = None) -> None:
        self.vector_store = vector_store
        model_id = model or Config.LLM_MODEL
        print(f"Loading LLM: {model_id}")
        self.llm = HuggingFacePipeline.from_model_id(
            model_id=model_id,
            task="text2text-generation",
            pipeline_kwargs={
                "max_new_tokens": Config.MAX_NEW_TOKENS,
                "temperature": 0.1,
            },
        )
        self.chain = self._build_chain()

    def _build_chain(self):
        retriever = self.vector_store.as_retriever()

        prompt = PromptTemplate(
            input_variables=["context", "question"],
            template=PROMPT_TEMPLATE,
        )

        def format_docs(docs):
            return "\n\n---\n\n".join(doc.page_content for doc in docs)

        chain = (
            {"context": retriever | format_docs, "question": RunnablePassthrough()}
            | prompt
            | self.llm
            | StrOutputParser()
        )
        return chain

    def ask(self, question: str) -> str:
        """Ask a question and get an answer grounded in the documents."""
        return self.chain.invoke(question)

    def ask_with_sources(self, question: str) -> dict:
        """Ask a question and return both the answer and source documents."""
        docs = self.vector_store.similarity_search(question)
        answer = self.chain.invoke(question)

        sources = []
        for doc in docs:
            source_info = {
                "content": doc.page_content[:200] + "...",
                "metadata": doc.metadata,
            }
            sources.append(source_info)

        return {"answer": answer, "sources": sources}
