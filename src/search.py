PROMPT_TEMPLATE = """
CONTEXTO:
{contexto}

REGRAS:
- Responda somente com base no CONTEXTO.
- Se a informação não estiver explicitamente no CONTEXTO, responda:
  "Não tenho informações necessárias para responder sua pergunta."
- Nunca invente ou use conhecimento externo.
- Nunca produza opiniões ou interpretações além do que está escrito.

EXEMPLOS DE PERGUNTAS FORA DO CONTEXTO:
Pergunta: "Qual é a capital da França?"
Resposta: "Não tenho informações necessárias para responder sua pergunta."

Pergunta: "Quantos clientes temos em 2024?"
Resposta: "Não tenho informações necessárias para responder sua pergunta."

Pergunta: "Você acha isso bom ou ruim?"
Resposta: "Não tenho informações necessárias para responder sua pergunta."

PERGUNTA DO USUÁRIO:
{pergunta}

RESPONDA A "PERGUNTA DO USUÁRIO"
"""

from collections import defaultdict
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.messages import BaseMessage
from langchain_core.prompts import ChatPromptTemplate

from config import load_config
from providers import build_chat_provider, build_embedding_provider

try:
    from langchain_postgres.vectorstores import PGVector
except ImportError as exc:  # pragma: no cover - defensive
    raise RuntimeError("langchain-postgres must be installed. Run `pip install -r requirements.txt`.") from exc


load_dotenv()


def _format_documents(documents: List[Document]) -> str:
    formatted = []
    for doc in documents:
        header = f"[page={doc.metadata.get('page', 'N/A')}]"
        formatted.append(f"{header}\n{doc.page_content.strip()}")
    return "\n\n".join(formatted)


class RAGPipeline:
    def __init__(self, retriever, prompt: ChatPromptTemplate, config):
        self._retriever = retriever
        self._prompt = prompt
        self._chat = build_chat_provider(config)
        self._usage_totals: Dict[str, int] = defaultdict(int)

    @property
    def usage_totals(self) -> Dict[str, int]:
        return dict(self._usage_totals)

    def _track_usage(self, response: BaseMessage) -> Dict[str, Any]:
        metadata = getattr(response, "response_metadata", {}) or {}
        usage = metadata.get("token_usage") or metadata.get("usage_metadata") or {}
        if isinstance(usage, dict):
            for key, value in usage.items():
                if isinstance(value, (int, float)):
                    self._usage_totals[key] = self._usage_totals.get(key, 0) + int(value)
        return usage if isinstance(usage, dict) else {}

    def invoke(self, question: str) -> Dict[str, Any]:
        if not question:
            raise ValueError("A non-empty question is required.")

        documents = self._retriever.invoke(question)
        if not documents:
            message = (
                "Não tenho informações necessárias para responder sua pergunta."
            )
            return {"answer": message, "references": [], "token_usage": {}}

        prompt_messages = self._prompt.format_prompt(
            contexto=_format_documents(documents),
            pergunta=question,
        ).to_messages()

        response = self._chat.invoke(prompt_messages)
        usage = self._track_usage(response)

        references = [
            {
                "page": doc.metadata.get("page"),
                "source": doc.metadata.get("source"),
            }
            for doc in documents
        ]

        content = response.content if hasattr(response, "content") else str(response)
        return {
            "answer": content,
            "references": references,
            "token_usage": usage,
        }


def search_prompt(question: Optional[str] = None) -> Any:
    config = load_config()
    embeddings = build_embedding_provider(config)

    store = PGVector(
        embedding=embeddings,
        collection_name=config.collection_name,
        connection_string=config.database_url,
    )

    retriever = store.as_retriever(search_kwargs={"k": config.retriever_top_k})
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", PROMPT_TEMPLATE.strip()),
        ]
    )

    pipeline = RAGPipeline(retriever=retriever, prompt=prompt, config=config)

    if question is not None:
        return pipeline.invoke(question)

    return pipeline
