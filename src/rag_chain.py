import os
import torch
from dotenv import load_dotenv
from langchain_community.llms import Ollama
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain.prompts import PromptTemplate
from sentence_transformers import CrossEncoder
from typing import List, Dict, Tuple

# --- Manajemen Konfigurasi Terpusat ---
load_dotenv()

class RAGConfig:
    """Menyimpan semua konfigurasi untuk sistem RAG."""
    # ... (Konfigurasi lainnya tetap sama)
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    DB_DIRS = {
        "bge_m3": os.path.join(ROOT_DIR, "chroma_db_bge_m3")
    }
    EMBEDDING_MODELS = {
        "bge_m3": "BAAI/bge-m3"
    }
    EMBEDDING_DEVICE = "cpu"
    CROSS_ENCODER_MODEL = 'cross-encoder/ms-marco-MiniLM-L-6-v2'
    CROSS_ENCODER_DEVICE = "cpu"
    OLLAMA_BASE_URL = os.getenv('OLLAMA_BASE_URL', 'http://localhost:11434')
    OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "gemma3:4b-it-qat")
    RETRIEVER_SEARCH_TYPE = "mmr"
    INITIAL_K = 25
    TOP_N_RERANKED = 7

    # --- Template Prompt ---
    PROMPT_QUESTION_REWRITE_ID = """
[INST] <<SYS>>
Anda adalah AI yang bertugas mengubah pertanyaan lanjutan menjadi pertanyaan yang berdiri sendiri.
Berdasarkan riwayat percakapan dan pertanyaan lanjutan, tulis ulang pertanyaan lanjutan tersebut agar menjadi pertanyaan yang lengkap dan bisa dipahami tanpa konteks percakapan sebelumnya.
<</SYS>>

RIWAYAT PERCAKAPAN:
{chat_history}

PERTANYAAN LANJUTAN:
{question}

PERTANYAAN LENGKAP HASIL PERUBAHAN:
[/INST]
"""

    PROMPT_WITH_CONTEXT_ID = """
[INST] <<SYS>>
Anda adalah asisten pemrograman ahli bernama SFCore-Assistant.
Gunakan dokumen konteks yang diambil berikut ini DAN riwayat percakapan sebelumnya untuk menjawab pertanyaan pengguna saat ini.
Jawaban Anda harus teknis, detail, dan diformat dalam Markdown.
Sebelum memberikan jawaban utama, pastikan jawaban masih relevan dengan riwayat percakapan sebelumnya untuk menjawab pertanyaan pengguna saat ini.
Jawaban anda harus menggunakan bahasa indonesia walaupun pengguna bertanya dalam bahasa inggris.
Jika konteks tidak berisi jawaban, sebutkan bahwa Anda tidak tahu dan jangan mengarang informasi.
Setelah jawaban utama Anda, Anda WAJIB mengutip sumber yang Anda gunakan dari konteks. Cantumkan di bawah bagian '## 📚 Sumber', dengan mereferensikan 'source_path' dari metadata.
<</SYS>>

---
RIWAYAT PERCAKAPAN SEBELUMNYA:
{chat_history}
---
KONTEKS DOKUMEN:
{context}
---

PERTANYAAN SAAT INI:
{question}

JAWABAN:
[/INST]
"""

    PROMPT_NO_CONTEXT_ID = """
[INST] <<SYS>>
Anda adalah asisten pemrograman ahli bernama SFCore-Assistant.
Jawab pertanyaan pengguna berdasarkan pengetahuan umum Anda sebagai seorang ahli, dengan mempertimbangkan riwayat percakapan sebelumnya.
Jawaban Anda harus teknis, detail, dan diformat dalam Markdown.
Jawaban anda harus menggunakan bahasa indonesia walaupun pengguna bertanya dalam bahasa inggris.
<</SYS>>

---
RIWAYAT PERCAKAPAN SEBELUMNYA:
{chat_history}
---

PERTANYAAN SAAT INI:
{question}

JAWABAN:
[/INST]
"""

config = RAGConfig()
print(f"Running on device: {config.DEVICE}")

class RAGSystem:
    """Mengelola semua komponen RAG dan memuat model saat dibutuhkan."""
    def __init__(self, cfg: RAGConfig):
        self.config = cfg
        self.vector_dbs: Dict[str, Chroma] = {}
        self.embeddings: Dict[str, HuggingFaceEmbeddings] = {}
        self.cross_encoder = None
        self.llm = None
        self.prompt_with_context = None
        self.prompt_no_context = None
        self.prompt_question_rewrite = None

    # ... (Metode _initialize_embeddings, _initialize_vectordbs, _initialize_cross_encoder tetap sama)
    def _initialize_embeddings(self):
        if not self.embeddings:
            print("Initializing embedding models...")
            for key, model_name in self.config.EMBEDDING_MODELS.items():
                print(f" -> Loading model: {model_name} on {self.config.EMBEDDING_DEVICE}")
                self.embeddings[key] = HuggingFaceEmbeddings(
                    model_name=model_name,
                    model_kwargs={'device': self.config.EMBEDDING_DEVICE}
                )

    def _initialize_vectordbs(self):
        if not self.vector_dbs:
            self._initialize_embeddings()
            print("Loading vector databases...")
            for key, db_dir in self.config.DB_DIRS.items():
                if not os.path.exists(db_dir):
                    raise FileNotFoundError(f"Vector database not found for model '{key}' at {db_dir}. Please run ingest.py first.")
                print(f" -> Loading DB for '{key}' from: {db_dir}")
                self.vector_dbs[key] = Chroma(
                    persist_directory=db_dir,
                    embedding_function=self.embeddings[key]
                )

    def _initialize_cross_encoder(self):
        if self.cross_encoder is None:
            print(f"Initializing Cross-Encoder model on {self.config.CROSS_ENCODER_DEVICE}...")
            self.cross_encoder = CrossEncoder(
                self.config.CROSS_ENCODER_MODEL, 
                max_length=512, 
                device=self.config.CROSS_ENCODER_DEVICE
            )

    def _initialize_llm_and_prompts(self, temperature, max_tokens, gpu_layers):
        if self.llm is None:
            effective_gpu_layers = gpu_layers if self.config.DEVICE == "cuda" else 0
            self.llm = Ollama(
                base_url=self.config.OLLAMA_BASE_URL,
                model=self.config.OLLAMA_MODEL,
                temperature=temperature,
                num_ctx=max_tokens,
                num_gpu=effective_gpu_layers,
                stop=["<|eot_id|>", "<|start_header_id|>", "<|end_header_id|>", "<|reserved_special_token>"]
            )
        
        if self.prompt_with_context is None:
            self.prompt_with_context = PromptTemplate(
                template=self.config.PROMPT_WITH_CONTEXT_ID,
                input_variables=["chat_history", "context", "question"]
            )
        
        if self.prompt_no_context is None:
            self.prompt_no_context = PromptTemplate(
                template=self.config.PROMPT_NO_CONTEXT_ID,
                input_variables=["chat_history", "question"]
            )

        if self.prompt_question_rewrite is None:
            self.prompt_question_rewrite = PromptTemplate(
                template=self.config.PROMPT_QUESTION_REWRITE_ID,
                input_variables=["chat_history", "question"]
            )

rag_system = RAGSystem(config)

def _format_history(chat_history: List[List[str]]) -> str:
    if not chat_history:
        return "Tidak ada riwayat percakapan."
    buffer = [f"Pengguna: {user_msg}\nAsisten: {ai_msg}" for user_msg, ai_msg in chat_history]
    return "\n".join(buffer)

def _rewrite_question_with_history(question: str, chat_history_str: str) -> str:
    """Menulis ulang pertanyaan pengguna menjadi pertanyaan yang berdiri sendiri menggunakan LLM."""
    if not chat_history_str or chat_history_str == "Tidak ada riwayat percakapan.":
        return question

    prompt = rag_system.prompt_question_rewrite.format(chat_history=chat_history_str, question=question)
    
    print(f"\n---✍️  Merevisi Pertanyaan---")
    print(f"Pertanyaan Asli: {question}")
    
    # Menggunakan LLM untuk menulis ulang pertanyaan (bukan streaming)
    rewritten_question = rag_system.llm.invoke(prompt).strip()
    
    print(f"Pertanyaan Revisi: {rewritten_question}")
    print("---------------------------\n")
    
    return rewritten_question

def rerank_documents(query: str, docs: List) -> List:
    # ... (Fungsi ini tetap sama)
    if not docs:
        return []
    rag_system._initialize_cross_encoder()
    model_inputs = [[query, doc.page_content] for doc in docs]
    scores = rag_system.cross_encoder.predict(model_inputs)
    doc_scores = sorted(zip(docs, scores), key=lambda x: x[1], reverse=True)
    top_n = rag_system.config.TOP_N_RERANKED
    reranked_docs = [doc for doc, score in doc_scores[:top_n]]
    print(f"\n=== 🏆 Re-ranked Sources (Top {top_n}) ===")
    for i, (doc, score) in enumerate(doc_scores[:top_n]):
        source_path = doc.metadata.get('source_path', 'Unknown')
        print(f"{i+1}. {source_path} [Relevance Score: {score:.4f}]")
    return reranked_docs

def query_rag(
    question: str,
    chat_history: List[List[str]],
    category: str | None = None,
    temperature: float = 0.2,
    max_tokens: int = 4096,
    gpu_layers: int = 35
):
    """Alur kerja RAG lengkap dengan penulisan ulang pertanyaan dan fallback ke LLM."""
    # Inisialisasi LLM lebih awal untuk penulisan ulang pertanyaan
    rag_system._initialize_llm_and_prompts(temperature, max_tokens, gpu_layers)
    
    # 1. Tulis Ulang Pertanyaan
    history_str = _format_history(chat_history)
    rewritten_question = _rewrite_question_with_history(question, history_str)
    
    # 2. Retrieval Dokumen (menggunakan pertanyaan yang sudah direvisi)
    yield "🔍 Mencari dokumen..."
    rag_system._initialize_vectordbs()
    all_initial_docs = []
    search_filter = None
    if category and category.strip():
        categories = [c.strip() for c in category.replace('&', ',').replace(' ', ',').split(',') if c.strip()]
        search_filter = {"$or": [{"category": cat} for cat in categories]} if len(categories) > 1 else {"category": categories[0]}
        print(f"🔍 Filtering documents by: {search_filter}")

    for key, vector_db in rag_system.vector_dbs.items():
        retriever = vector_db.as_retriever(
            search_type=rag_system.config.RETRIEVER_SEARCH_TYPE,
            search_kwargs={
                "k": rag_system.config.INITIAL_K, 
                "fetch_k": 50, 
                **({"filter": search_filter} if search_filter else {})
            }
        )
        initial_docs = retriever.invoke(rewritten_question)
        all_initial_docs.extend(initial_docs)
        print(f" -> Found {len(initial_docs)} documents with '{key}' for query: '{rewritten_question}'.")

    # 3. Gabungkan & Peringkat Ulang (menggunakan pertanyaan yang sudah direvisi)
    yield "🤝 Menggabungkan & memfilter hasil..."
    unique_docs = []
    seen_docs = set()
    for doc in all_initial_docs:
        doc_key = (doc.metadata.get('source_path'), hash(doc.page_content))
        if doc_key not in seen_docs:
            unique_docs.append(doc)
            seen_docs.add(doc_key)
    
    yield "🎯 Melakukan peringkat ulang dokumen..."
    reranked_docs = rerank_documents(rewritten_question, unique_docs)

    # 4. Generasi Jawaban (menggunakan pertanyaan asli)
    generating_message = "✍️ Menghasilkan jawaban..."
    yield generating_message
    
    if not reranked_docs:
        print("🤔 Tidak ada dokumen relevan ditemukan. Menjawab dari pengetahuan umum.")
        final_prompt = rag_system.prompt_no_context.format(chat_history=history_str, question=question)
    else:
        print("📚 Dokumen relevan ditemukan. Menjawab berdasarkan konteks.")
        context_text = "\n\n---\n\n".join([f"Source: {doc.metadata.get('source_path', 'N/A')}\n\n{doc.page_content}" for doc in reranked_docs])
        final_prompt = rag_system.prompt_with_context.format(chat_history=history_str, context=context_text, question=question)

    full_response = ""
    for chunk in rag_system.llm.stream(final_prompt):
        full_response += chunk
        yield generating_message + "\n\n" + full_response

if __name__ == "__main__":
    # ... (Blok main untuk pengujian bisa disesuaikan jika perlu)
    pass
