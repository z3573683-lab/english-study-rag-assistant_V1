from typing import Optional  # أنواع البيانات | type hints

import re  # قراءة retryDelay | parse retryDelay
import json  # ملف الكاش | cache file
import time  # الانتظار | waiting
import hashlib  # مفتاح الكاش | cache key
import logging  # التسجيل | logging
from pathlib import Path  # المسارات | paths

from langchain_core.embeddings import Embeddings  # الواجهة الأساسية | base interface
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings  # موديلات Gemini | Gemini models

from .config import Config  # الإعدادات | config
from .quota import get_guard  # حارس الحصة اليومية | the daily quota guard


log = logging.getLogger(__name__)  # مسجّل الملف | file logger


class EmbeddingQuotaError(RuntimeError):  # حصة الـ Embeddings اليومية خلصت | daily embedding quota is used up
    pass


class CachedEmbeddings(Embeddings):  # كاش على الدرايف + تهدئة + إعادة محاولة | Drive cache + pacing + retries
    def __init__(self, inner, model: str, path, batch_size: int = 16, delay_s: float = 12.0, max_retries: int = 5, sleep=time.sleep):
        self.inner, self.model, self.path = inner, model, Path(path)
        self.batch_size, self.max_retries, self.sleep = batch_size, max_retries, sleep
        self.per_text = delay_s / batch_size  # ثواني لكل نص | seconds per text
        self.ready_at = 0.0  # أقرب وقت للنداء الجاي | earliest next call
        self.cache = {}
        if self.path.exists():  # حمّل اللي اتحسب قبل كده | load what was computed before
            for row in self.path.read_text(encoding="utf-8").splitlines():
                try:
                    rec = json.loads(row)
                    self.cache[rec["k"]] = rec["v"]
                except (json.JSONDecodeError, KeyError):  # سطر ناقص | a half-written line
                    continue

    def _key(self, kind: str, text: str) -> str:
        return hashlib.sha256(f"{self.model}|{kind}|{text}".encode()).hexdigest()

    def _save(self, key: str, vector) -> None:  # احفظ فوراً عشان نكمل لو وقع | save at once so a crash loses nothing
        self.cache[key] = vector
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write("\n" + json.dumps({"k": key, "v": vector}))

    def _call(self, fn, n_texts: int):  # نداء واحد بتهدئة وإعادة محاولة | one paced call with retries
        for attempt in range(self.max_retries):
            wait = self.ready_at - time.monotonic()
            if wait > 0:
                self.sleep(wait)
            self.ready_at = time.monotonic() + self.per_text * n_texts
            try:
                return fn()
            except Exception as e:
                text = repr(e).lower()
                if "perday" in text or "per day" in text:  # مفيش فايدة من الإعادة | retrying is pointless
                    raise EmbeddingQuotaError("embedding quota exhausted for today; it resets at midnight Pacific time") from e
                temporary = any(t in text for t in ("429", "resource_exhausted", "503", "unavailable", "timeout"))
                if not temporary or attempt == self.max_retries - 1:
                    raise
                hint = re.search(r"retry(?:delay| in)\D{0,6}(\d+(?:\.\d+)?)\s*s", text)  # المدة اللي جوجل طلبتها | Google's requested delay
                delay = float(hint.group(1)) + 2 if hint else min(30 * (attempt + 1), 90)
                log.warning("embedding call limited, waiting %.0fs (attempt %s)", delay, attempt + 1)
                self.sleep(delay)

    def embed_documents(self, texts):
        keys = [self._key("doc", t) for t in texts]
        missing = list({k: t for k, t in zip(keys, texts) if k not in self.cache}.items())  # الجديد بس | only new texts
        for i in range(0, len(missing), self.batch_size):
            batch = missing[i:i + self.batch_size]
            vectors = self._call(lambda: self.inner.embed_documents([t for _, t in batch]), len(batch))
            for (key, _), vector in zip(batch, vectors):
                self._save(key, list(vector))
        return [self.cache[k] for k in keys]

    def embed_query(self, text):
        key = self._key("query", text)
        if key not in self.cache:
            self._save(key, list(self._call(lambda: self.inner.embed_query(text), 1)))
        return self.cache[key]


def build_embeddings(cfg: Config) -> CachedEmbeddings:  # موديل الـ Embeddings بكاش | cached embeddings model
    return CachedEmbeddings(
        GoogleGenerativeAIEmbeddings(model=cfg.embedding_model), cfg.embedding_model,
        Path(cfg.output_dir) / "embedding_cache.jsonl",
        cfg.embed_batch_size, cfg.embed_delay_s, cfg.embed_max_retries,
    )


def build_llm(cfg: Config, model: Optional[str] = None, temperature: Optional[float] = None) -> ChatGoogleGenerativeAI:  # موديل الإجابة | the answer model
    name = model or cfg.llm_model  # اسم الموديل | the model name
    return ChatGoogleGenerativeAI(  # أنشئ الموديل | create the model
        model=name,  # الاسم | the name
        temperature=cfg.temperature if temperature is None else temperature,  # الحرارة | temperature
        max_retries=cfg.max_retries,  # محاولات الطلب | request retries
        callbacks=[get_guard(cfg, name)],  # كل نداء بيتعدّ والحارس بيوقف عند الحد | every call is counted and the guard stops at the limit
    )  # نهاية الإنشاء | end of creation
