import re  # التعابير النمطية | regular expressions
import hashlib  # حساب البصمات | hashing
from pathlib import Path  # المسارات | paths
from typing import List, Tuple  # أنواع البيانات | type hints

from langchain_core.documents import Document  # كائن المستند | document object
from langchain_community.document_loaders import PyPDFLoader  # قارئ PDF | PDF loader
from langchain_text_splitters import CharacterTextSplitter, RecursiveCharacterTextSplitter, TokenTextSplitter  # المقسّمات | splitters

from .config import Config  # الإعدادات | config

SUPPORTED = {".pdf"}  # الصيغ المدعومة | supported file types
INGEST_VERSION = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12]  # بصمة هذا الملف | fingerprint of this file
MIN_PAGE_CHARS = 20  # أقل طول لصفحة فيها نص فعلاً | minimum length for a page with real text


def clean_text(text: str) -> str:  # تنضيف خفيف | light cleaning
    text = text.replace("\x00", " ")  # شيل الرموز الفاضية | remove null bytes
    text = re.sub(r"(?:/g\d+){2,}", " ", text)  # رموز الرسومات | figure glyph junk
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)  # الصق الكلمة المقطوعة بشرطة | join hyphenated words
    text = re.sub(r"[ \t]+", " ", text)  # وحّد المسافات | collapse spaces
    text = re.sub(r"\n{3,}", "\n\n", text)  # قلّل الأسطر الفاضية | collapse blank lines
    return text.strip()  # شيل الفراغات من الأطراف | trim the edges


def tokenize_words(text: str) -> List[str]:  # كلمات إنجليزي صغيرة | lowercase English words
    return re.findall(r"[a-z0-9]+", text.lower())  # حروف وأرقام بس | letters and digits only


def file_hash(path: Path) -> str:  # بصمة محتوى الملف | content fingerprint
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]  # أول 16 حرف | first 16 characters


def list_files(data_dir: str) -> List[Path]:  # الملفات المدعومة في الفولدر | supported files in the folder
    folder = Path(data_dir)  # المجلد | the folder
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED and not p.name.startswith("."))  # رتّبها | sort them


def load_file_documents(path) -> List[Document]:  # صفحات الملف كمستندات | the file's pages as documents
    path = Path(path)  # حوّل لمسار | make it a path
    pages = PyPDFLoader(str(path)).load()  # Document لكل صفحة | one Document per page
    docs = []  # القائمة النهائية | the final list
    for p in pages:  # لكل صفحة | for each page
        text = clean_text(p.page_content)  # نضّف النص | clean the text
        if len(text) < MIN_PAGE_CHARS:  # صفحة بلا نص | page without text
            continue  # تخطّاها | skip it
        docs.append(Document(page_content=text, metadata={"source": path.name, "page": int(p.metadata.get("page", 0))}))  # احتفظ بـ source وpage | keep source and page
    return docs  # رجّع الصفحات | return the pages


def load_folder(data_dir: str) -> Tuple[List[Document], List[str]]:  # حمّل كل الملفات | load every file
    docs, empty = [], []  # الصفحات والملفات الفاضية | pages and empty files
    for path in list_files(data_dir):  # لكل ملف | for each file
        file_docs = load_file_documents(path)  # صفحاته | its pages
        if file_docs:  # لو فيه نص | if it has text
            docs.extend(file_docs)  # أضفها | add them
        else:  # لو مفيش نص (ممسوح ضوئياً) | no text (scanned)
            empty.append(path.name)  # سجّل اسمه | record its name
    return docs, empty  # رجّع النتيجة | return the result


def make_splitter(cfg: Config):  # اختيار المقسّم من الإعدادات | choose the splitter from the config
    if cfg.splitter == "character":  # مقسّم الحروف | character splitter
        return CharacterTextSplitter(separator="\n", chunk_size=cfg.chunk_size, chunk_overlap=cfg.chunk_overlap, length_function=len)  #
    if cfg.splitter == "token":  # مقسّم الـ tokens | token splitter
        return TokenTextSplitter(chunk_size=cfg.chunk_size, chunk_overlap=cfg.chunk_overlap)  # بالـ tokens | by tokens
    return RecursiveCharacterTextSplitter(chunk_size=cfg.chunk_size, chunk_overlap=cfg.chunk_overlap)  # الافتراضي | the default


def drop_duplicate_chunks(chunks: List[Document]) -> Tuple[List[Document], int]:  # شيل المقاطع المكررة | drop duplicate chunks
    seen, unique = set(), []  # اللي شفناه والفريد | seen set and unique list
    for c in chunks:  # لكل مقطع | for each chunk
        key = re.sub(r"\s+", " ", c.page_content).strip().lower()  # نص موحّد للمقارنة | normalized text to compare
        if key in seen:  # لو شفناه قبل كده | if seen before
            continue  # تخطّاه | skip it
        seen.add(key)  # سجّله | remember it
        unique.append(c)  # احتفظ بيه | keep it
    return unique, len(chunks) - len(unique)  # الفريد وعدد المحذوف | unique chunks and number dropped


def chunk_documents(docs: List[Document], cfg: Config) -> Tuple[List[Document], int]:  # قسّم لمقاطع | split into chunks
    chunks = make_splitter(cfg).split_documents(docs)  # الـ metadata بتتنسخ لكل مقطع | metadata is copied to each chunk
    if cfg.drop_duplicates:  # لو الإعداد شغّال | if enabled
        return drop_duplicate_chunks(chunks)  # شيل المكرر | drop duplicates
    return chunks, 0  # من غير حذف | without dropping
