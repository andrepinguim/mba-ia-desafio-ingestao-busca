from pathlib import Path
from typing import List

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_postgres.vectorstores import PGVector

from config import AppConfig, load_config
from providers import build_embedding_provider


load_dotenv()


def _load_documents(pdf_path: Path) -> List:
    loader = PyPDFLoader(str(pdf_path))
    return loader.load()


def _split_documents(config: AppConfig, documents: List) -> List:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.chunk_size,
        chunk_overlap=config.chunk_overlap,
        add_start_index=True,
    )
    return splitter.split_documents(documents)


def _persist_documents(config: AppConfig, documents: List) -> None:
    embeddings = build_embedding_provider(config)
    kwargs = {
        "documents": documents,
        "embedding": embeddings,
        "collection_name": config.collection_name,
        "connection_string": config.database_url,
    }
    try:
        PGVector.from_documents(pre_delete_collection=True, **kwargs)
        return
    except TypeError:
        pass

    store = PGVector(
        embedding=embeddings,
        collection_name=config.collection_name,
        connection_string=config.database_url,
    )
    delete_collection = getattr(store, "delete_collection", None)
    if callable(delete_collection):
        try:
            delete_collection()  # type: ignore[misc]
        except Exception:  # pragma: no cover - best effort cleanup
            pass
        store = PGVector(
            embedding=embeddings,
            collection_name=config.collection_name,
            connection_string=config.database_url,
        )
    store.add_documents(documents)


def ingest_pdf() -> None:
    config = load_config()
    pdf_path = Path(config.pdf_path or "document.pdf")

    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF file not found at {pdf_path}")

    documents = _load_documents(pdf_path)
    if not documents:
        raise ValueError("No pages were loaded from the PDF. Confirm the file is not empty.")

    chunks = _split_documents(config, documents)
    if not chunks:
        raise ValueError("The splitter did not produce any chunks. Review chunk settings.")

    _persist_documents(config, chunks)
    print(f"Ingested {len(chunks)} chunks from {pdf_path.name} into collection '{config.collection_name}'.")


if __name__ == "__main__":
    ingest_pdf()
