from io import BytesIO
from pathlib import Path
import shutil
import sys

from bs4 import BeautifulSoup
from pypdf import PdfReader
import requests
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.docstore.document import Document
from langchain_community.vectorstores import FAISS

from utils import VECTOR_STORE_DIR, ensure_openai_api_key, get_embeddings, load_environment


def read_pdf_documents(pdf_path: Path) -> list[Document]:
    """Read a PDF file and convert each page into a LangChain document."""
    with pdf_path.open("rb") as file_handle:
        return read_pdf_stream_documents(file_handle, source_label=pdf_path.name)


def read_pdf_stream_documents(file_stream, source_label: str) -> list[Document]:
    """Read a PDF file-like object and convert each page into a LangChain document."""
    reader = PdfReader(file_stream)
    documents = []

    for page_index, page in enumerate(reader.pages, start=1):
        page_text = page.extract_text() or ""
        cleaned_text = page_text.strip()

        if not cleaned_text:
            continue

        documents.append(
            Document(
                page_content=cleaned_text,
                metadata={
                    "source": source_label,
                    "page": page_index,
                },
            )
        )

    return documents


def read_pdf_url_documents(url: str) -> list[Document]:
    """Fetch a PDF from a URL and convert each page into LangChain documents."""
    response = requests.get(url, timeout=30)
    response.raise_for_status()
    return read_pdf_stream_documents(BytesIO(response.content), source_label=url)


def read_webpage_documents(url: str) -> list[Document]:
    """Fetch a web page, extract readable text, and store it as a LangChain document."""
    response = requests.get(url, timeout=30)
    response.raise_for_status()

    soup = BeautifulSoup(response.text, "html.parser")

    for element in soup(["script", "style", "noscript"]):
        element.decompose()

    page_text = soup.get_text(separator="\n")
    cleaned_lines = [line.strip() for line in page_text.splitlines() if line.strip()]
    cleaned_text = "\n".join(cleaned_lines)

    if not cleaned_text:
        return []

    return [
        Document(
            page_content=cleaned_text,
            metadata={
                "source": url,
                "page": "Web",
            },
        )
    ]


def build_vector_store(pdf_path: Path) -> None:
    """Load a PDF, split it into chunks, embed it, and save a FAISS index locally."""
    build_vector_store_from_sources(pdf_paths=[pdf_path], doc_urls=[])


def build_vector_store_from_paths(pdf_paths: list[Path]) -> None:
    """Load one or more PDFs, split them into chunks, embed them, and save a FAISS index locally."""
    build_vector_store_from_sources(pdf_paths=pdf_paths, doc_urls=[])


def build_vector_store_from_sources(pdf_paths: list[Path], doc_urls: list[str]) -> None:
    """Load local PDFs and linked docs, split them into chunks, embed them, and save a FAISS index locally."""
    documents = []

    for pdf_path in pdf_paths:
        documents.extend(read_pdf_documents(pdf_path))

    for doc_url in doc_urls:
        if doc_url.lower().endswith(".pdf"):
            documents.extend(read_pdf_url_documents(doc_url))
        else:
            documents.extend(read_webpage_documents(doc_url))

    if not documents:
        raise ValueError("The uploaded documents did not contain readable text.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150,
    )
    split_documents = splitter.split_documents(documents)

    embeddings = get_embeddings()
    vector_store = FAISS.from_documents(split_documents, embeddings)

    if VECTOR_STORE_DIR.exists():
        shutil.rmtree(VECTOR_STORE_DIR)

    vector_store.save_local(str(VECTOR_STORE_DIR))


def main() -> None:
    """CLI entry point for indexing a support PDF into a local FAISS store."""
    load_environment()
    ensure_openai_api_key()

    if len(sys.argv) < 2:
        print("Usage: python ingest.py /path/to/support_guide.pdf [more_guide_pdfs...]")
        sys.exit(1)

    pdf_paths = [Path(argument).expanduser().resolve() for argument in sys.argv[1:]]

    for pdf_path in pdf_paths:
        if not pdf_path.exists():
            print(f"File not found: {pdf_path}")
            sys.exit(1)

        if pdf_path.suffix.lower() != ".pdf":
            print(f"Please provide PDF files only. Invalid file: {pdf_path}")
            sys.exit(1)

    try:
        build_vector_store_from_sources(pdf_paths=pdf_paths, doc_urls=[])
    except Exception as error:
        print(f"Failed to build vector store: {error}")
        sys.exit(1)

    print(f"Vector store created successfully in: {VECTOR_STORE_DIR}")


if __name__ == "__main__":
    main()
