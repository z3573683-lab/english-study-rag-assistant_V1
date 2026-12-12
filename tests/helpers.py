import re  # التعابير النمطية | regular expressions
import math  # الحساب | math
import hashlib  # البصمات | hashing

from langchain_chroma import Chroma  # قاعدة المتجهات | the vector store
from langchain_core.documents import Document  # كائن المستند | document object
from langchain_core.embeddings import Embeddings  # الصنف الأساسي | base class

from study_rag.config import Config  # الإعدادات | config


class FakeEmbeddings(Embeddings):  # Embeddings وهمية وثابتة | fake, deterministic embeddings
    dim = 64  # طول الـ vector | vector length

    def _vec(self, text):  # حوّل نص لـ vector | turn text into a vector
        v = [0.0] * self.dim  # vector فاضي | an empty vector
        for w in re.findall(r"[a-z0-9]+", text.lower()):  # لكل كلمة | for each word
            v[int(hashlib.md5(w.encode()).hexdigest(), 16) % self.dim] += 1.0  # زوّد خانتها | bump its slot
        n = math.sqrt(sum(x * x for x in v)) or 1.0  # الطول | the length
        return [x / n for x in v]  # وحّد الطول | normalize

    def embed_documents(self, texts):  # للمستندات | for documents
        return [self._vec(t) for t in texts]  # vector لكل نص | a vector per text

    def embed_query(self, text):  # للسؤال | for the query
        return self._vec(text)  # vector السؤال | the query vector


DOCS = [  # مستندات تجريبية | sample documents
    Document(page_content="Photosynthesis lets plants turn light, water and carbon dioxide into sugar and oxygen.", metadata={"source": "bio.pdf", "page": 0}),  # أحياء | biology
    Document(page_content="A Python list stores ordered items and you can append, remove and slice them.", metadata={"source": "code.pdf", "page": 1}),  # برمجة | coding
    Document(page_content="A football match has two halves of forty five minutes each with a referee.", metadata={"source": "sport.pdf", "page": 2}),  # رياضة | sport
]  # نهاية القائمة | end of the list
FILES = ["bio.pdf", "code.pdf", "sport.pdf"]  # أسماء الملفات | file names


def make_vs(tmp_path):  # ابنِ فهرس تجريبي | build a sample index
    return Chroma.from_documents(DOCS, FakeEmbeddings(), collection_name="t" + tmp_path.name[-8:], persist_directory=str(tmp_path))  # Chroma حقيقية | a real Chroma


def isolated_cfg(tmp_path, **kw):  # إعدادات معزولة عن الحصة الحقيقية | settings isolated from the real quota
    base = {"output_dir": str(tmp_path), "quota_file": str(tmp_path / "quota.json")}  # مسارات مؤقتة | temporary paths
    base.update(kw)  # أضف التعديلات | add the overrides
    return Config(**base)  # الإعدادات | the config
