import os
import glob
import re
import torch
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import List, Dict, Any

from langchain.docstore.document import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter, MarkdownHeaderTextSplitter
from langchain_community.document_loaders import (
    PyPDFLoader, TextLoader, JSONLoader, UnstructuredHTMLLoader, 
    UnstructuredWordDocumentLoader, UnstructuredExcelLoader, WebBaseLoader
)
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

# --- Konfigurasi & Deteksi Perangkat --- #

# Deteksi perangkat secara dinamis (GPU jika ada, jika tidak CPU)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Running on device: {DEVICE}")

# Tentukan path dasar
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOCS_DIR = os.path.join(ROOT_DIR, "docs")

# Konfigurasi untuk pemecahan teks (chunking)
CHUNK_CONFIG = {
    "chunk_size": 1200,
    "chunk_overlap": 150
}

# Ukuran batch untuk menambahkan dokumen ke ChromaDB
INGEST_BATCH_SIZE = 4

# --- Konfigurasi Multi-Embedding --- #
# Model embedding State-of-the-Art yang direkomendasikan.
EMBEDDING_MODELS = {
    "bge_m3": "BAAI/bge-m3"
}

DB_DIRS = {
    "bge_m3": os.path.join(ROOT_DIR, "chroma_db_bge_m3")
}

# --- Pemecah Teks (Text Splitters) --- #

def get_language_splitter(language: str) -> RecursiveCharacterTextSplitter:
    """Membuat text splitter yang sesuai untuk bahasa pemrograman."""
    return RecursiveCharacterTextSplitter.from_language(
        language=language, **CHUNK_CONFIG
    )

MARKDOWN_SPLITTER = MarkdownHeaderTextSplitter(
    headers_to_split_on=[
        ("#", "Header 1"),
        ("##", "Header 2"),
        ("###", "Header 3"),
    ],
    strip_headers=False,
    return_each_line=False
)

GENERIC_SPLITTER = RecursiveCharacterTextSplitter(**CHUNK_CONFIG)

# --- Pemuat & Pemroses Dokumen --- #

LOADER_MAPPING = {
    ".pdf": PyPDFLoader,
    ".json": lambda path: JSONLoader(path, jq_schema=".", text_content=False),
    ".html": UnstructuredHTMLLoader,
    ".docx": UnstructuredWordDocumentLoader,
    ".xlsx": UnstructuredExcelLoader,
    ".xls": UnstructuredExcelLoader,
    ".md": TextLoader, # Kita akan handle markdown secara khusus
    ".txt": TextLoader,
    # Kode
    ".cs": TextLoader,
    ".vue": TextLoader,
    ".py": TextLoader,
    ".js": TextLoader,
    ".ts": TextLoader,
    ".java": TextLoader,
    ".go": TextLoader,
}

LANGUAGE_MAPPING = {
    ".cshtml": "razor",
    ".html": "html",
    ".css": "css",  
    ".cs": "csharp",
    ".py": "python",
    ".vue": "vue",
    ".js": "js",
    ".ts": "typescript",
    ".java": "java",
    ".go": "go",
    ".md": "markdown"
}

def load_web_documents(json_file_path: str) -> List[Document]:
    """Memuat dokumen dari daftar URL yang ada di file JSON."""
    web_docs = []
    try:
        with open(json_file_path, 'r', encoding='utf-8') as f:
            urls_data = json.load(f)
        
        for item in urls_data:
            url = item.get("url")
            if not url:
                print(f"⚠️ Skipping item in {json_file_path}: 'url' key not found.")
                continue
            
            try:
                loader = WebBaseLoader(url)
                docs_from_url = loader.load()
                
                for doc in docs_from_url:
                    doc.metadata["source_path"] = url # URL sebagai source_path
                    doc.metadata["category"] = item.get("category", "web") # Kategori dari JSON atau default 'web'
                    doc.metadata["title"] = item.get("title", doc.metadata.get("title", url)) # Judul dari JSON atau dari loader
                    web_docs.append(doc)
                print(f"✅ Loaded content from URL: {url}")
            except Exception as e:
                print(f"❌ Error loading content from URL {url}: {e}")
    except Exception as e:
        print(f"❌ Error reading web sources JSON file {json_file_path}: {e}")
    return web_docs

def process_file(file_path: str) -> List[Document]:
    """Memuat, memecah, dan memberi metadata pada satu file lokal."""
    try:
        ext = os.path.splitext(file_path)[1].lower()
        loader_class = LOADER_MAPPING.get(ext)
        if not loader_class:
            print(f"⚠️  Skipping file with unsupported extension: {file_path}")
            return []

        loader = loader_class(file_path)
        docs = loader.load()

        # Pilih text splitter yang sesuai
        language = LANGUAGE_MAPPING.get(ext)
        if language == "markdown":
            # Untuk markdown, kita baca mentah dan split dengan header
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
            chunks = MARKDOWN_SPLITTER.split_text(content)
        elif language:
            splitter = get_language_splitter(language)
            chunks = splitter.split_documents(docs)
        else:
            chunks = GENERIC_SPLITTER.split_documents(docs)

        # Tambahkan metadata yang kaya pada setiap chunk
        rel_path = os.path.relpath(file_path, DOCS_DIR)
        category = os.path.dirname(rel_path) or "general"
        
        for chunk in chunks:
            chunk.metadata["category"] = category
            chunk.metadata["source_path"] = rel_path
            if language == "markdown" and "Header 1" in chunk.metadata:
                chunk.metadata["heading"] = chunk.metadata["Header 1"]
                if "Header 2" in chunk.metadata:
                    chunk.metadata["heading"] += " > " + chunk.metadata["Header 2"]

        print(f"✅ Processed and chunked: {rel_path}")
        return chunks

    except Exception as e:
        print(f"❌ Error processing {file_path}: {e}")
        return []

def ingest_documents():
    """Fungsi utama untuk menyerap semua dokumen dan membuat embedding ganda."""
    if not os.path.exists(DOCS_DIR):
        raise ValueError(f"Docs directory not found: {DOCS_DIR}")

    # 1. Muat dan pecah semua dokumen (hanya dilakukan sekali)
    all_files = [p for p in glob.glob(os.path.join(DOCS_DIR, "**", "*"), recursive=True) if os.path.isfile(p)]
    
    web_sources_file = os.path.join(DOCS_DIR, "web_sources.json")
    all_web_chunks = []
    if os.path.exists(web_sources_file):
        print(f"🌐 Found web sources file: {web_sources_file}")
        web_documents = load_web_documents(web_sources_file)
        for doc in web_documents:
            chunks = GENERIC_SPLITTER.split_documents([doc])
            all_web_chunks.extend(chunks)
        print(f"✅ Total web chunks created: {len(all_web_chunks)}")

    if not all_files and not all_web_chunks:
        print("⚠️ No documents found. Exiting.")
        return

    print(f"🚀 Found {len(all_files)} local files. Starting parallel ingestion...")
    all_chunks = []
    with ProcessPoolExecutor() as executor:
        future_to_file = {executor.submit(process_file, file_path): file_path for file_path in all_files}
        for future in as_completed(future_to_file):
            try:
                file_chunks = future.result()
                all_chunks.extend(file_chunks)
            except Exception as e:
                print(f"❌ A worker process failed for {future_to_file[future]}: {e}")

    all_chunks.extend(all_web_chunks)

    if not all_chunks:
        print("⚠️ No content could be chunked. Exiting.")
        return

    print(f"\n✅ Total chunks created: {len(all_chunks)}")

    # Buat ID unik untuk setiap chunk
    chunk_ids = []
    for i, chunk in enumerate(all_chunks):
        source = chunk.metadata.get('source_path', '')
        # Gunakan hash dari konten untuk ID yang lebih stabil jika konten berubah
        content_hash = hash(chunk.page_content)
        chunk_ids.append(f"{source}_{i}_{content_hash}")

    # 2. Proses embedding dan penyimpanan untuk setiap model
    for model_key, model_name in EMBEDDING_MODELS.items():
        db_dir = DB_DIRS[model_key]
        print(f"\n--- Processing for model: {model_name} ---")
        
        print(f"🧠 Initializing embedding model on {DEVICE}...")
        embeddings = HuggingFaceEmbeddings(
            model_name=model_name,
            model_kwargs={'device': DEVICE},
            encode_kwargs={'device': DEVICE, 'batch_size': 4}
        )
        
        print(f"💾 Initializing vector store at: {db_dir}")
        vector_db = Chroma(
            persist_directory=db_dir,
            embedding_function=embeddings,
            collection_metadata={"hnsw:space": "cosine"}
        )
        
        # Proses penambahan dokumen dalam batch untuk efisiensi
        total_chunks = len(all_chunks)
        for i in range(0, total_chunks, INGEST_BATCH_SIZE):
            batch_chunks = all_chunks[i:i + INGEST_BATCH_SIZE]
            batch_ids = chunk_ids[i:i + INGEST_BATCH_SIZE]
            
            print(f"  -> Processing batch {i//INGEST_BATCH_SIZE + 1}/{(total_chunks + INGEST_BATCH_SIZE - 1)//INGEST_BATCH_SIZE}...")
            vector_db.add_documents(documents=batch_chunks, ids=batch_ids)
        print(f"✅ Ingestion for model '{model_key}' complete.")

    print("\n🎉 All ingestions complete. Vector stores are ready.")

if __name__ == "__main__":
    ingest_documents()
