from pathlib import Path
from typing import List

from langchain_community.document_loaders import PyPDFDirectoryLoader, CSVLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from get_embedding import get_embeddings_huggingface, get_embeddings_bedrock
from langchain_community.vectorstores.chroma import Chroma



CHROMA_PATH = "chroma"
def load_pdfs(pdf_dir: str) -> List[Document]:
    loader = PyPDFDirectoryLoader(pdf_dir)
    docs = loader.load()
    # Tag source type
    for d in docs:
        d.metadata["source_type"] = "product_docs_or_blog"
    return docs


def load_csvs(csv_dir: str) -> List[Document]:
    docs: List[Document] = []
    for csv_path in Path(csv_dir).glob("*.csv"):
        loader = CSVLoader(file_path=str(csv_path))
        docs.extend(loader.load())
    # Tag source type
    for d in docs:
        d.metadata["source_type"] = "forum"
    return docs


def split_documents(documents: List[Document]) -> List[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=80,
        length_function=len,
        is_separator_regex=False,
    )
    return splitter.split_documents(documents)
def calculate_chunk_ids(chunks):

    # This will create IDs like "data/monopoly.pdf:6:2"
    # Page Source : Page Number : Chunk Index

    last_page_id = None
    current_chunk_index = 0

    for chunk in chunks:
        source = chunk.metadata.get("source")
        page = chunk.metadata.get("page")
        current_page_id = f"{source}:{page}"

        # If the page ID is the same as the last one, increment the index.
        if current_page_id == last_page_id:
            current_chunk_index += 1
        else:
            current_chunk_index = 0

        # Calculate the chunk ID.
        chunk_id = f"{current_page_id}:{current_chunk_index}"
        last_page_id = current_page_id

        # Add it to the page meta-data.
        chunk.metadata["id"] = chunk_id

    return chunks

def add_to_chroma(chunks: list[Document]):
    # Load the existing database.
    db = Chroma(
        persist_directory=CHROMA_PATH, embedding_function=get_embeddings_huggingface()
    )

    # Calculate Page IDs.
    chunks_with_ids = calculate_chunk_ids(chunks)

    # Add or Update the documents.
    existing_items = db.get(include=[])  # IDs are always included by default
    existing_ids = set(existing_items["ids"])
    print(f"Number of existing documents in DB: {len(existing_ids)}")

    # Only add documents that don't exist in the DB.
    new_chunks = []
    for chunk in chunks_with_ids:
        if chunk.metadata["id"] not in existing_ids:
            new_chunks.append(chunk)

    if len(new_chunks):
        print(f"Adding new documents: {len(new_chunks)}")
        new_chunk_ids = [chunk.metadata["id"] for chunk in new_chunks]
        db.add_documents(new_chunks, ids=new_chunk_ids)
        db.persist()
    else:
        print("No new documents to add")


# ---- PDFs ----
pdf_docs = load_pdfs("/Users/jack/Documents/ExampleWare_RAG/data/pdfs")
pdf_chunks = split_documents(pdf_docs)

print("PDF pages:", len(pdf_docs))
print("PDF chunks:", len(pdf_chunks))
print(pdf_chunks[0].page_content[:300])
print(pdf_chunks[0].metadata)

# ---- CSVs ----
csv_docs = load_csvs("/Users/jack/Documents/ExampleWare_RAG/data/csv")
csv_chunks = split_documents(csv_docs)

print("CSV rows/documents:", len(csv_docs))
print("CSV chunks:", len(csv_chunks))
print(csv_chunks[0].page_content[:300])
print(csv_chunks[0].metadata)

# ---- Add to Chroma DB ----
add_to_chroma(pdf_chunks + csv_chunks)