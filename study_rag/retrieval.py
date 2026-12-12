import json  # سجل الفهرسة | index log
import shutil  # مسح الفولدرات | delete folders
import hashlib  # البصمات | hashing
import uuid  # أسماء عشوائية | random names
import logging  # تسجيل الأخطاء | logging
from pathlib import Path  # المسارات | paths
from typing import Dict, List, Optional, Tuple  # أنواع البيانات | type hints

from langchain_chroma import Chroma  # قاعدة المتجهات | the vector store
from langchain_core.documents import Document  # كائن المستند | document object

from .config import Config  # الإعدادات | config
from .ingest import INGEST_VERSION, chunk_documents, file_hash, list_files, load_file_documents  # أدوات القراءة | loading tools

log = logging.getLogger(__name__)  # مسجّل هذا الملف | this file's logger

DOC_DESCRIPTION = "Pages of English study PDF files such as lectures, notes and book chapters"  # وصف المحتوى للـ self-query | content description for self-query


def reset_index_dir(path) -> None:  # امسح فولدر الفهرس | delete an index folder
    try:  # جرّب تفريغ كاش Chroma | try clearing Chroma's cache
        from chromadb.api.shared_system_client import SharedSystemClient  # كاش Chroma | Chroma's cache
        SharedSystemClient.clear_system_cache()  # لازم قبل المسح | needed before deleting
    except Exception:  # لو مش متاح | if unavailable
        pass  # كمّل | carry on
    shutil.rmtree(path, ignore_errors=True)  # امسح الفولدر | delete the folder


class IndexManager:  # مسؤول بناء وفتح الفهرس | builds and opens the index
    def __init__(self, cfg: Config, embeddings):  # التهيئة | initializer
        self.cfg = cfg  # الإعدادات | the config
        self.embeddings = embeddings  # موديل الـ Embeddings | the embeddings model

    def fingerprint(self) -> str:  # بصمة إعدادات الفهرس | fingerprint of the index settings
        c = self.cfg  # اختصار | shortcut
        raw = f"{c.splitter}|{c.chunk_size}|{c.chunk_overlap}|{c.drop_duplicates}|{c.embedding_model}|{INGEST_VERSION}"  # كل ما يغيّر المقاطع | everything that changes the chunks
        return hashlib.sha256(raw.encode()).hexdigest()[:10]  # أول 10 حروف | first 10 characters

    @property  # خاصية بدل دالة | a property instead of a method
    def path(self) -> Path:  # فولدر الفهرس لهذه الإعدادات | this settings' index folder
        return Path(self.cfg.index_dir) / self.fingerprint()  # الفولدر + البصمة | folder + fingerprint

    def _open(self) -> Chroma:  # افتح أو أنشئ المجموعة | open or create the collection
        return Chroma(  # أنشئ Chroma | create Chroma
            collection_name=self.cfg.collection,  # اسم المجموعة | collection name
            embedding_function=self.embeddings,  # موديل الـ Embeddings | embeddings model
            persist_directory=str(self.path),  # مكان الحفظ | where to save
        )  # نهاية الإنشاء | end of creation

    def _add_batches(self, vs: Chroma, chunks: List[Document]) -> None:  # أضف على دفعات | add in batches
        size = self.cfg.embed_batch_size  # التهدئة وإعادة المحاولة جوه CachedEmbeddings | pacing and retries live in CachedEmbeddings
        for i in range(0, len(chunks), size):  # لكل دفعة | for each batch
            vs.add_documents(chunks[i:i + size])  # embedding + تخزين | embed and store

    def build(self, data_dir: str) -> Tuple[Chroma, Dict]:  # ابنِ الفهرس أو افتح الموجود | build or reopen
        files = list_files(data_dir)  # الملفات | the files
        hashes = {f.name: file_hash(f) for f in files}  # بصمات الملفات | file fingerprints
        log_path = self.path / "index_log.json"  # سجل الفهرسة | the index log
        if log_path.exists():  # لو فيه فهرس قديم | if an older index exists
            saved = json.loads(log_path.read_text())  # اقرأ السجل | read the log
            if saved.get("hashes") == hashes:  # نفس الملفات | same files
                return self._open(), {**saved, "reused": True}  # افتح الموجود | reuse it
        reset_index_dir(self.path)  # ابدأ من صفر | start clean
        self.path.mkdir(parents=True, exist_ok=True)  # أنشئ الفولدر | create the folder
        docs, empty = [], []  # الصفحات والملفات الفاضية | pages and empty files
        for f in files:  # لكل ملف | for each file
            file_docs = load_file_documents(f)  # صفحاته | its pages
            if file_docs:  # لو فيه نص | if it has text
                docs.extend(file_docs)  # أضفها | add them
            else:  # لو فاضي | if empty
                empty.append(f.name)  # سجّله | record it
        chunks, dropped = chunk_documents(docs, self.cfg)  # قسّم وشيل المكرر | split and drop duplicates
        vs = self._open()  # افتح المجموعة | open the collection
        self._add_batches(vs, chunks)  # أضف المقاطع | add the chunks
        stats = {"hashes": hashes, "files": len(files), "pages": len(docs), "chunks": len(chunks), "dropped": dropped, "empty": empty}  # إحصائيات | statistics
        log_path.write_text(json.dumps(stats))  # سجّل بعد النجاح بس | write the log only after success
        return vs, {**stats, "reused": False}  # رجّع الفهرس والإحصائيات | return index and stats


def count_chunks(vs: Chroma) -> int:  # عدد المقاطع المخزنة | number of stored chunks
    return vs._collection.count()  #


def get_chunks(vs: Chroma) -> List[Document]:  # كل المقاطع من الفهرس | every chunk from the index
    data = vs.get(include=["documents", "metadatas"])  # اقرأ النصوص والـ metadata | read texts and metadata
    return [Document(page_content=d, metadata=m) for d, m in zip(data["documents"], data["metadatas"])]  # حوّلها لـ Documents | turn them into Documents


def resolve_file(name: Optional[str], available: List[str]) -> Optional[str]:  # مطابقة اسم الملف بصرامة | strict file-name matching
    if not name:  # لو مفيش اسم | if no name
        return None  # مفيش فلتر | no filter
    n = name.strip().lower()  # وحّد الاسم | normalize the name
    for f in available:  # لكل ملف | for each file
        if n == f.lower() or n == Path(f).stem.lower():  # تطابق تام | exact match
            return f  # رجّعه | return it
    hits = [f for f in available if n in f.lower()]  # احتواء | containment
    return hits[0] if len(hits) == 1 else None  # مطابقة واحدة بس | exactly one match only


def metadata_field_info() -> list:  # وصف حقول الـ metadata للـ self-query | metadata description for self-query
    from langchain_classic.chains.query_constructor.base import AttributeInfo  #
    return [  # قائمة الحقول | list of fields
        AttributeInfo(name="source", description="The name of the PDF file the chunk comes from, for example Lecture03.pdf", type="string"),  # حقل الملف | the file field
        AttributeInfo(name="page", description="The page number inside the PDF file, starting from 0", type="integer"),  # حقل الصفحة | the page field
    ]  # نهاية القائمة | end of the list


def build_retriever(vs: Chroma, cfg: Config, llm=None, file: Optional[str] = None):  # ابنِ الـ retriever | build the retriever
    kwargs = {"k": cfg.k}  # عدد النتايج | number of results
    if file and cfg.use_metadata_filter:  # لو حددنا ملف | if a file is given
        kwargs["filter"] = {"source": file}  # فلتر الـ metadata | metadata filter
    mode = cfg.retrieval_mode  # الطريقة | the mode
    if mode == "self_query" and "filter" in kwargs:  # اختيار المستخدم للملف أهم | the user's file choice wins
        return vs.as_retriever(search_type="similarity", search_kwargs=kwargs)  # ومن غير نداء موديل | and no model call
    if mode == "similarity":  # بحث بالتشابه | similarity search
        return vs.as_retriever(search_type="similarity", search_kwargs=kwargs)  # الأساس | the baseline
    if mode in ("mmr", "compression"):  # MMR (وcompression فوقه) | MMR (and compression on top)
        base = vs.as_retriever(search_type="mmr", search_kwargs={**kwargs, "fetch_k": cfg.fetch_k, "lambda_mult": cfg.lambda_mult})  # MMR | MMR
        if mode == "mmr":  # MMR بس | MMR only
            return base  # رجّعه | return it
        from langchain_classic.retrievers import ContextualCompressionRetriever  #
        from langchain_classic.retrievers.document_compressors import LLMChainExtractor  #
        compressor = LLMChainExtractor.from_llm(llm)  # الـ LLM اللي بيستخرج الجزء المرتبط | the LLM that extracts the relevant part
        return ContextualCompressionRetriever(base_compressor=compressor, base_retriever=base)  # compression فوق MMR | compression over MMR
    if mode == "self_query":  # الـ LLM بيطلّع الفلتر | the LLM writes the filter
        from langchain_classic.retrievers.self_query.base import SelfQueryRetriever  #
        return SelfQueryRetriever.from_llm(llm, vs, DOC_DESCRIPTION, metadata_field_info(), verbose=True, search_kwargs={"k": cfg.k})  #
    raise ValueError(f"unknown retrieval_mode: {mode!r}")  # طريقة غير معروفة | unknown mode


def other_retrievers(texts: List[str], embeddings) -> Dict[str, object]:  # SVM وTF-IDF | SVM and TF-IDF
    from langchain_community.retrievers import SVMRetriever, TFIDFRetriever  #
    return {  # القاموس | the dictionary
        "svm": SVMRetriever.from_texts(texts, embeddings),  # SVM بياخد Embeddings | SVM takes embeddings
        "tfidf": TFIDFRetriever.from_texts(texts),  # TF-IDF بياخد النصوص بس | TF-IDF takes only the texts
    }  # نهاية القاموس | end of the dictionary


def format_sources(sources: List[Dict]) -> str:  # اعرض المصادر للمستخدم | show sources to the user
    return "; ".join(f"{s['file']} p.{s['page'] + 1}" for s in sources)  # الصفحة تبدأ من 0 فنزوّد 1 | pages start at 0 so add 1


def build_session_index(paths, cfg: Config, embeddings, max_chunks: int = 300):  # فهرس خاص بزائر واحد في الذاكرة | one visitor's private in-memory index
    docs = []  # صفحات ملفات الزائر بس | only this visitor's pages
    for p in paths:  # لكل ملف | for each file
        docs.extend(load_file_documents(p))  # صفحاته | its pages
    chunks, _ = chunk_documents(docs, cfg)  # قسّم | split
    if not chunks:  # مفيش نص | no text
        raise ValueError("No readable text found (scanned PDFs are not supported).")
    if len(chunks) > max_chunks:  # حماية حصة الـ Embeddings | protect the embedding quota
        raise ValueError(f"These files are too large ({len(chunks)} chunks, the limit is {max_chunks}).")
    vs = Chroma(collection_name="session_" + uuid.uuid4().hex, embedding_function=embeddings)  # اسم عشوائي ومفيش حفظ على الديسك | random name, nothing saved to disk
    for i in range(0, len(chunks), cfg.embed_batch_size):  # على دفعات | in batches
        vs.add_documents(chunks[i:i + cfg.embed_batch_size])
    return vs, sorted({c.metadata["source"] for c in chunks}), len(chunks)
