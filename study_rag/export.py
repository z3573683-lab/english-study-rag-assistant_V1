import re  # التعابير النمطية | regular expressions
import shutil  # نسخ ومسح الفولدرات | copying and deleting folders
from importlib import metadata  # إصدارات المكتبات المثبّتة | installed package versions
from pathlib import Path  # المسارات | paths
from typing import Dict, List, Optional

import pandas as pd  # الجداول | tables

PACKAGES = [  # المكتبات المطلوبة | the required packages
    "langchain", "langchain-classic", "langchain-core", "langchain-community", "langchain-google-genai",  # LangChain | LangChain
    "langchain-chroma", "langchain-text-splitters", "chromadb", "pypdf", "lark", "scikit-learn", "tiktoken",  # الباقي | the rest
    "pandas", "numpy", "gradio",  # البيانات والواجهة | data and UI
]  # نهاية القائمة | end of the list
SECRET_PATTERN = re.compile(r"AIza[0-9A-Za-z_\-]{20,}")  # شكل مفاتيح جوجل | the shape of Google API keys
TEXT_SUFFIXES = {".py", ".md", ".txt", ".json", ".jsonl", ".csv", ".yml", ".yaml", ".toml", ".cfg", ".ipynb", ""}  # الملفات النصية | text files

GITIGNORE = """__pycache__/
.pytest_cache/
.ipynb_checkpoints/
chroma_db/
outputs/
data/*.pdf
.env
quota_state.json
"""  # ما لا يُرفع على git | what stays out of git

README_TEMPLATE = """# 🎓 English Study RAG Assistant

Ask questions about your English PDF files and get answers **grounded in the documents**: every answer cites the **file and page**, remembers the conversation, and says *I don't know* when the documents do not contain the answer.

## Features
- **Grounded answers with sources** (file + page) and an explicit refusal when the context has no answer.
- **Configurable retrieval:** similarity, MMR, self-query and contextual compression, plus a per-file metadata filter.
- **Conversation memory:** four memory types and standalone-question rewriting for follow-ups.
- **Persistent, fingerprinted index:** it is rebuilt only when the files or the chunking settings change.
- **Daily request guard:** every model call is counted, the counter is persisted, and the app stops before the free-tier daily limit instead of failing.
- **Resumable evaluation:** generated and hand-written questions, LLM grading, retrieval metrics, checkpoints that continue the next day.
- **Gradio interface** and an offline test suite (no API calls).

## Architecture
```
PDFs -> load -> clean -> split -> drop duplicates -> embed -> Chroma
question -> [memory + standalone question] -> retriever -> chain -> answer + sources
                       every model call -> QuotaGuard (counts, persists, stops)
```

| Component | Implementation | File |
|---|---|---|
| Loading and chunking | `PyPDFLoader`, recursive / character / token splitters, duplicate removal | `study_rag/ingest.py` |
| Index and retrieval | Gemini embeddings, persistent Chroma, similarity / MMR / self-query / compression | `study_rag/retrieval.py` |
| Answering and chat | `RetrievalQA`, `ConversationalRetrievalChain`, four memory types | `study_rag/assistant.py` |
| Quota control | persistent daily request guard and call estimates | `study_rag/quota.py` |
| Evaluation | generated + hand-written Q&A, LLM grading, retrieval metrics, checkpoints | `study_rag/evaluation.py` |
| Interface | Gradio app (upload, ask, file filter, quota status) | `app.py` |

## Quick start
```bash
pip install -r requirements.txt
export GOOGLE_API_KEY="your-key"      # a Gemini key from Google AI Studio
python app.py                           # open http://localhost:7860 and upload a PDF
pytest -q tests                         # offline tests, no API calls
```
Upload your PDFs in the app; each browser session searches only its own files. Settings live in one dataclass, `study_rag/config.py`.

## Configuration
| Setting | Meaning |
|---|---|
| `retrieval_mode` | `similarity`, `mmr`, `self_query` or `compression` |
| `k`, `fetch_k`, `lambda_mult` | results, MMR candidates, relevance-vs-diversity balance |
| `chain_type` | `stuff`, `map_reduce` or `refine` |
| `memory_type` | `buffer`, `window`, `token_buffer` or `summary_buffer` |
| `chunk_size`, `chunk_overlap`, `splitter` | chunking |
| `daily_request_limit`, `quota_reserve` | per-model daily generation limit and safety margin (default __LIMIT__ and __RESERVE__) |

## Evaluation
The golden set mixes hand-written questions (the page is located automatically from a verified phrase in the PDF), a few generated questions that were reviewed by hand, and **unanswerable** questions that measure refusals. The answer model and the grading model are **different models**; the grader scores answers in batches (one call grades several answers).

Every rate below is shown with its sample size `n` and a 95% Wilson confidence interval:

__EVALUATION__

> With a few dozen questions the intervals are wide: read them as ranges, not as exact scores. Differences smaller than the interval are noise.

### Retrieval experiments
No generation calls are needed to compare retrieval settings:

__EXPERIMENTS__

## Deploy to Hugging Face Spaces
Creating a Gradio Space on CPU hardware currently needs a paid plan (PRO); check the current Spaces terms first.

1. Create a new Space with the **Gradio** SDK.
2. Upload `app.py`, `study_rag/`, `requirements.txt` and this README. Put this block at the very top of the Space's `README.md`:
```yaml
---
title: English Study RAG Assistant
emoji: 🎓
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: __GRADIO__
app_file: app.py
pinned: false
---
```
3. In **Settings -> Variables and secrets** add `GOOGLE_API_KEY`.
4. Do **not** upload PDFs to the Space: visitors upload their own, and each session searches only its own files. Ask them not to upload sensitive documents (text is sent to the Gemini API).

A public demo shares your key; the quota guard caps the day's usage and shows a clear message when it is reached.

## Limitations
- The free tier allows about 20 generation requests per day per model, so the full evaluation takes a few days (it resumes from checkpoints; grading is batched and uses a second model with its own quota).
- Sources are the retrieved chunks, not proof that the model used each one.
- Scanned PDFs (images) are not supported: they need OCR. Text inside figures is not read.
- The chains used (`RetrievalQA`, `ConversationalRetrievalChain`, classic memory) are marked deprecated in LangChain 1.x.

## Roadmap
Hybrid search with a reranker, multi-query retrieval, OCR and table extraction, question routing, per-user quotas and authentication for public demos, and a larger evaluation set with a separate grading model.

## Data and licensing
No documents are included. Download your own PDFs (for example a free book from its authors) and respect their licenses.
"""  # قالب الـ README | the README template


def pinned_requirements(packages: Optional[List[str]] = None) -> str:  # requirements.txt بإصدارات البيئة الفعلية | requirements.txt with the real installed versions
    lines = []  # الأسطر | the lines
    for name in packages or PACKAGES:  # لكل مكتبة | for each package
        try:  # جرّب قراءة الإصدار | try reading the version
            lines.append(f"{name}=={metadata.version(name)}")  # مثبّتة | pinned
        except metadata.PackageNotFoundError:  # مش مثبّتة | not installed
            lines.append(name)  # من غير إصدار | unpinned
    return "\n".join(lines) + "\n"  # النص | the text


def installed_version(name: str) -> str:  # إصدار مكتبة أو مجهول | a package version or unknown
    try:  # جرّب | try
        return metadata.version(name)  # الإصدار | the version
    except metadata.PackageNotFoundError:  # مش مثبّتة | not installed
        return "latest"  # قيمة بديلة | a fallback


def df_to_md(df: pd.DataFrame) -> str:  # حوّل جدول لـ markdown | turn a table into markdown
    cols = [str(c) for c in df.columns]  # أسماء الأعمدة | column names
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]  # العنوان والفاصل | header and separator
    for _, row in df.iterrows():  # لكل صف | for each row
        lines.append("| " + " | ".join("" if pd.isna(v) else str(v) for v in row) + " |")  # الصف | the row
    return "\n".join(lines)  # النص | the text


def metrics_to_md(metrics: Dict) -> str:  # حوّل قاموس مقاييس لجدول | turn a metrics dict into a table
    lines = ["| Metric | Value |", "|---|---|"]  # العنوان | the header
    for key, value in metrics.items():  # لكل مقياس | for each metric
        lines.append(f"| `{key}` | {value} |")  # الصف | the row
    return "\n".join(lines)  # النص | the text


def render_readme(metrics: Optional[Dict] = None, experiments: Optional[pd.DataFrame] = None, limit: int = 20, reserve: int = 2) -> str:  # ولّد الـ README | render the README
    evaluation = metrics_to_md(metrics) if metrics else "_Run the baseline evaluation in the notebook to fill this table._"  # جدول التقييم | the evaluation table
    experiment_table = df_to_md(experiments) if experiments is not None and len(experiments) else "_Run the retrieval experiments in the notebook to fill this table._"  # جدول التجارب | the experiments table
    text = README_TEMPLATE.replace("__EVALUATION__", evaluation).replace("__EXPERIMENTS__", experiment_table)  # املا الجداول | fill the tables
    return text.replace("__LIMIT__", str(limit)).replace("__RESERVE__", str(reserve)).replace("__GRADIO__", installed_version("gradio"))  # املا القيم | fill the values


def scan_for_secrets(root) -> List[str]:  # دوّر على نص شبه مفتاح API | look for API-key-like text
    hits = []  # الملفات المشبوهة | suspicious files
    for path in Path(root).rglob("*"):  # لكل ملف | for each file
        if path.is_file() and path.suffix.lower() in TEXT_SUFFIXES:  # الملفات النصية بس | text files only
            try:  # جرّب القراءة | try reading
                text = path.read_text(encoding="utf-8", errors="ignore")  # المحتوى | the content
            except OSError:  # مش مقروء | unreadable
                continue  # تخطّاه | skip it
            if SECRET_PATTERN.search(text):  # لو فيه مفتاح | if a key is found
                hits.append(str(path))  # سجّله | record it
    return hits  # الملفات المشبوهة | the suspicious files


def export_project(project_dir, source_dir=".", results_dir=None, readme_text: str = "", requirements_text: str = "") -> List[str]:  # صدّر المشروع كامل | export the whole project
    project = Path(project_dir)  # مجلد المشروع | the project folder
    source = Path(source_dir)  # مصدر الكود | the code source
    shutil.rmtree(project, ignore_errors=True)  # ابدأ نضيف | start clean
    project.mkdir(parents=True)  # أنشئ المجلد | create the folder
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache", ".ipynb_checkpoints")  # اللي يتجاهل | what to skip
    shutil.copytree(source / "study_rag", project / "study_rag", ignore=ignore)  # كود المشروع | the package
    if (source / "tests").exists():  # لو فيه اختبارات | if there are tests
        shutil.copytree(source / "tests", project / "tests", ignore=ignore)  # الاختبارات | the tests
    if (source / "app.py").exists():  # لو فيه واجهة | if there is an app
        shutil.copy(source / "app.py", project / "app.py")  # الواجهة | the app
    (project / "README.md").write_text(readme_text, encoding="utf-8")  # الـ README | the README
    (project / "requirements.txt").write_text(requirements_text, encoding="utf-8")  # المتطلبات | the requirements
    (project / ".gitignore").write_text(GITIGNORE, encoding="utf-8")  # ما يُتجاهل | the ignore file
    (project / "data").mkdir()  # مجلد الملفات فاضي | an empty data folder
    (project / "data" / ".gitkeep").write_text("", encoding="utf-8")  # يخلّي الفولدر موجود | keeps the folder
    (project / "data" / "README.md").write_text("Put your PDF files here (they are not included because of their licenses).\n", encoding="utf-8")  # تعليمات | instructions
    if results_dir:  # لو فيه نتايج | if there are results
        (project / "docs").mkdir()  # مجلد النتايج | the results folder
        for name in ["golden.jsonl", "golden_draft.jsonl", "baseline_results.csv", "experiments_retrieval.csv", "experiments_full.csv"]:  # الملفات المهمة | the important files
            if (Path(results_dir) / name).exists():  # لو موجود | if present
                shutil.copy(Path(results_dir) / name, project / "docs" / name)  # انسخه | copy it
    hits = scan_for_secrets(project)  # فحص المفاتيح | the secret scan
    if hits:  # لو فيه مفتاح | if a key was found
        shutil.rmtree(project, ignore_errors=True)  # امسح التصدير | delete the export
        raise RuntimeError("API-key-like text found, export cancelled: " + ", ".join(hits))  # أوقف | stop
    return sorted(str(p.relative_to(project)) for p in project.rglob("*") if p.is_file())  # قايمة الملفات | the file list
