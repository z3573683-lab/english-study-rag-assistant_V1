import pandas as pd  # الجداول | tables
import pytest  # أدوات الاختبار | test tools
from langchain_core.documents import Document  # كائن المستند | document object

from helpers import DOCS, FILES, FakeEmbeddings, make_vs  # أدوات الاختبار المشتركة | shared test helpers
from study_rag.assistant import CallCounter, format_result, is_refusal, sources_from_docs  # أدوات المساعد | assistant tools
from study_rag.config import Config  # الإعدادات | config
from study_rag.evaluation import flatten_qa_pair, overlap_ratio, parse_grade, summarize_eval  # أدوات التقييم | evaluation tools
from study_rag.ingest import chunk_documents, clean_text
from study_rag.models import CachedEmbeddings, EmbeddingQuotaError
from study_rag.retrieval import IndexManager, build_session_index, build_retriever, format_sources, resolve_file  # أدوات الاسترجاع | retrieval tools


# ---------- config ----------
def test_config_rejects_bad_values():  # الإعدادات الغلط لازم ترفض | bad settings must be rejected
    with pytest.raises(ValueError):  # متوقع خطأ | an error is expected
        Config(retrieval_mode="mmrr")  # اسم غلط | a typo
    with pytest.raises(ValueError):  # متوقع خطأ | an error is expected
        Config(chunk_size=100, chunk_overlap=100)  # تداخل كبير | overlap too large
    with pytest.raises(ValueError):  # متوقع خطأ | an error is expected
        Config(k=10, fetch_k=5)  # مرشحين أقل من النتايج | fewer candidates than results


# ---------- ingest ----------
def test_clean_text_joins_hyphenated_words_and_spaces():  # التنضيف | cleaning
    assert clean_text("infor-\nmation   is   key") == "information is key"  # لصق وتوحيد مسافات | join and collapse spaces


def test_chunks_keep_metadata_and_drop_duplicates():  # المقاطع والمكرر | chunks and duplicates
    doc = Document(page_content="word " * 400, metadata={"source": "a.pdf", "page": 3})  # مستند طويل | a long document
    chunks, dropped = chunk_documents([doc, doc], Config(chunk_size=200, chunk_overlap=20))  # نفس المستند مرتين | the same document twice
    assert dropped > 0  # اتشال مكرر | duplicates were dropped
    assert all(c.metadata == {"source": "a.pdf", "page": 3} for c in chunks)  # الـ metadata اتنقلت | metadata carried over


def test_keep_duplicates_when_disabled():  # لو الإعداد مقفول | when disabled
    doc = Document(page_content="word " * 400, metadata={"source": "a.pdf", "page": 0})  # مستند | a document
    _, dropped = chunk_documents([doc, doc], Config(chunk_size=200, chunk_overlap=20, drop_duplicates=False))  # من غير حذف | no dropping
    assert dropped == 0  # مفيش حذف | nothing dropped


def test_character_based_splitters_work():  # المقسّمات الاتنين من غير تحميل | the two splitters that need no download
    doc = Document(page_content="Sentence one. " * 200, metadata={"source": "a.pdf", "page": 0})  # مستند | a document
    for name in ["recursive", "character"]:  # النوعين | both types
        chunks, _ = chunk_documents([doc], Config(splitter=name, chunk_size=300, chunk_overlap=30, drop_duplicates=False))  # قسّم | split
        assert len(chunks) >= 1  # فيه ناتج | there is output


# ---------- retrieval ----------
def test_similarity_finds_the_right_file(tmp_path):  # البحث بالتشابه | similarity search
    retriever = build_retriever(make_vs(tmp_path), Config(retrieval_mode="similarity", k=1))  # k=1 | k=1
    assert retriever.invoke("how do plants make sugar from light")[0].metadata["source"] == "bio.pdf"  # الملف الصح | the right file


def test_metadata_filter_restricts_to_one_file(tmp_path):  # فلتر الملف | file filter
    retriever = build_retriever(make_vs(tmp_path), Config(retrieval_mode="similarity", k=3), file="sport.pdf")  # فلتر | filter
    docs = retriever.invoke("plants light sugar")  # سؤال بعيد عن الملف | a question far from the file
    assert docs and all(d.metadata["source"] == "sport.pdf" for d in docs)  # كلهم من الملف | all from that file


def test_mmr_returns_k_results(tmp_path):  # MMR | MMR
    retriever = build_retriever(make_vs(tmp_path), Config(retrieval_mode="mmr", k=2, fetch_k=3))  # k=2 وfetch_k=3 | k=2, fetch_k=3
    assert len(retriever.invoke("plants light")) == 2  # بيرجّع k | returns k


def test_filter_can_be_turned_off(tmp_path):  # الفلتر المقفول | filter switched off
    cfg = Config(retrieval_mode="similarity", k=3, use_metadata_filter=False)  # من غير فلتر | no filter
    docs = build_retriever(make_vs(tmp_path), cfg, file="sport.pdf").invoke("plants light sugar")  # مع ملف | with a file
    assert any(d.metadata["source"] != "sport.pdf" for d in docs)  # الفلتر اتتجاهل | the filter was ignored


def test_resolve_file_is_strict():  # المطابقة الصارمة | strict matching
    files = ["Chapter1_Intro.pdf", "Chapter2_Models.pdf"]  # ملفات | files
    assert resolve_file("chapter1_intro", files) == "Chapter1_Intro.pdf"  # بدون الامتداد | without extension
    assert resolve_file("Chapter2", files) == "Chapter2_Models.pdf"  # احتواء فريد | a unique containment
    assert resolve_file("chapter", files) is None  # أكتر من احتمال | ambiguous
    assert resolve_file("zzz", files) is None  # مش موجود | not found
    assert resolve_file(None, files) is None  # مفيش اسم | no name


def test_index_fingerprint_changes_with_chunk_size():  # بصمة الفهرس | index fingerprint
    a = IndexManager(Config(chunk_size=1000), None).fingerprint()  # بصمة 1000 | fingerprint for 1000
    b = IndexManager(Config(chunk_size=600, chunk_overlap=100), None).fingerprint()  # بصمة 600 | fingerprint for 600
    assert a != b  # لازم تختلف | must differ


# ---------- assistant helpers ----------
def test_is_refusal():  # اكتشاف الرفض | refusal detection
    assert is_refusal("I don't know") and is_refusal("  i don\u2019t know.")  # عبارات الرفض | refusal phrases
    assert not is_refusal("Plants make sugar from light.")  # إجابة عادية | a normal answer


def test_sources_are_unique_and_pages_shown_from_one():  # المصادر | sources
    docs = [DOCS[0], DOCS[0], DOCS[1]]  # مقطع مكرر | a repeated chunk
    sources = sources_from_docs(docs)  # المصادر | the sources
    assert sources == [{"file": "bio.pdf", "page": 0}, {"file": "code.pdf", "page": 1}]  # من غير تكرار | no repeats
    assert format_sources(sources) == "bio.pdf p.1; code.pdf p.2"  # الصفحة + 1 | page + 1


def test_call_counter_counts_and_resets():  # العدّاد | the counter
    c = CallCounter()  # عدّاد جديد | a new counter
    c.on_chat_model_start({}, [])  # نداء chat | a chat call
    c.on_chat_model_start({}, [])  # نداء chat تاني | another chat call
    assert c.summary()["calls"] == 2  # اتنين | two
    c.reset()  # صفّر | reset
    assert c.summary()["calls"] == 0  # صفر | zero


def test_format_result_shows_standalone_question_and_sources():  # عرض النتيجة | result view
    r = {"question": "and why?", "generated_question": "Why do we split text?", "answer": "To fit the context.", "sources": [{"file": "a.pdf", "page": 4}], "refused": False, "retrieved": [], "error_detail": ""}  # نتيجة | a result
    text = format_result(r)  # اعرضها | format it
    assert "standalone: Why do we split text?" in text and "a.pdf p.5" in text  # السؤال المستقل والمصدر | standalone question and source


# ---------- evaluation helpers ----------
def test_flatten_qa_pair_handles_nested_and_flat():  # فرد ناتج التوليد | flatten generator output
    assert flatten_qa_pair({"qa_pairs": {"query": "q", "answer": "a"}}) == {"query": "q", "answer": "a"}  # متداخل | nested
    assert flatten_qa_pair({"query": "q", "answer": "a"}) == {"query": "q", "answer": "a"}  # مسطّح | flat
    assert flatten_qa_pair({"qa_pairs": {"query": "q"}}) is None  # ناقص | incomplete


def test_parse_grade_handles_both_keys_and_incorrect():  # قراءة التقدير | reading grades
    assert parse_grade({"results": "CORRECT"}) is True  # المفتاح results | key results
    assert parse_grade({"text": "CORRECT"}) is True  # المفتاح text القديم | the old key text
    assert parse_grade({"results": "INCORRECT"}) is False  # INCORRECT فيها CORRECT | INCORRECT contains CORRECT
    assert parse_grade({}) is False  # فاضي | empty


def test_overlap_ratio_detects_copying():  # كشف النسخ | copy detection
    text = "photosynthesis lets plants turn light into sugar"  # مقطع | a passage
    assert overlap_ratio("photosynthesis lets plants turn light into sugar", text) == 1.0  # نسخ كامل | a full copy
    assert overlap_ratio("how do cars use fuel", text) == 0.0  # مفيش علاقة | unrelated


def test_summarize_eval_metrics():  # المقاييس | the metrics
    df = pd.DataFrame([  # جدول تجريبي | a sample table
        {"type": "answerable", "refused": False, "retrieval_hit": True, "judge_correct": True, "error": "", "calls": 1},  # صح | correct
        {"type": "answerable", "refused": True, "retrieval_hit": False, "judge_correct": False, "error": "", "calls": 1},  # رفض غلط | false refusal
        {"type": "unanswerable", "refused": True, "retrieval_hit": None, "judge_correct": None, "error": "", "calls": 1},  # رفض صح | correct refusal
    ])  # نهاية الجدول | end of the table
    m = summarize_eval(df)  # لخّص | summarize
    assert m["retrieval_hit"] == 0.5 and m["false_refusal"] == 0.5 and m["refusal_acc"] == 1.0  # القيم | the values
    assert m["calls_per_q"] == 1.0 and m["errors"] == 0  # النداءات والأخطاء | calls and errors


# ---------- quota safety ----------
class CountingEmbeddings:  # بيعدّ النداءات | counts calls
    def __init__(self, errors=()):
        self.texts, self.errors = 0, list(errors)

    def embed_documents(self, texts):
        if self.errors:
            raise RuntimeError(self.errors.pop(0))
        self.texts += len(texts)
        return [[1.0, 0.0] for _ in texts]


def test_embedding_cache_survives_restart(tmp_path):
    first, second = CountingEmbeddings(), CountingEmbeddings()
    CachedEmbeddings(first, "m", tmp_path / "c.jsonl", delay_s=0).embed_documents(["a", "b", "a"])
    CachedEmbeddings(second, "m", tmp_path / "c.jsonl", delay_s=0).embed_documents(["a", "b"])
    assert first.texts == 2 and second.texts == 0


def test_embedding_waits_for_retry_delay(tmp_path):
    waits = []
    inner = CountingEmbeddings(["429 RESOURCE_EXHAUSTED {'retryDelay': '27s'}"])
    CachedEmbeddings(inner, "m", tmp_path / "c.jsonl", delay_s=0, sleep=waits.append).embed_documents(["a"])
    assert waits == [29.0] and inner.texts == 1


def test_embedding_daily_limit_stops_without_retry(tmp_path):
    inner = CountingEmbeddings(["429 quota PerDay", "unused"])
    with pytest.raises(EmbeddingQuotaError):
        CachedEmbeddings(inner, "m", tmp_path / "c.jsonl", delay_s=0).embed_documents(["a"])
    assert len(inner.errors) == 1


def test_self_query_respects_the_chosen_file(tmp_path):
    retriever = build_retriever(make_vs(tmp_path), Config(retrieval_mode="self_query", k=3), file="sport.pdf")
    assert all(d.metadata["source"] == "sport.pdf" for d in retriever.invoke("plants light"))


def test_each_session_sees_only_its_own_files(tmp_path, monkeypatch):
    import study_rag.retrieval as r
    monkeypatch.setattr(r, "load_file_documents", lambda p: [Document(page_content=f"secret notes of {p} " * 5, metadata={"source": p, "page": 0})])
    a, files_a, _ = build_session_index(["alice.pdf"], Config(), FakeEmbeddings())
    b, files_b, _ = build_session_index(["bob.pdf"], Config(), FakeEmbeddings())
    assert files_a == ["alice.pdf"] and files_b == ["bob.pdf"]
    assert {d.metadata["source"] for d in a.similarity_search("notes", k=10)} == {"alice.pdf"}
    assert {d.metadata["source"] for d in b.similarity_search("notes", k=10)} == {"bob.pdf"}


def test_glyph_junk_is_removed():
    assert clean_text("Fold /g4/g4/g1/g10 text") == "Fold text"
