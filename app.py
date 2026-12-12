import os  # المتغيرات | environment
from pathlib import Path  # المسارات | paths
from typing import Optional  # أنواع البيانات | type hints

import gradio as gr  # مكتبة الواجهة | the UI library
try:  # لو الجهاز ZeroGPU لازم يلاقي دالة GPU | ZeroGPU spaces expect a GPU function
    import spaces

    @spaces.GPU
    def _gpu_placeholder():
        return None
except ImportError:  # لو شغّال على جهازك أو Colab | running locally or on Colab
    pass

from study_rag.assistant import StudyAssistant  # المساعد | the assistant
from study_rag.config import Config, load_api_key  # الإعدادات والمفتاح | config and key
from study_rag.models import build_embeddings, build_llm  # الموديلات | models
from study_rag.quota import get_guard  # حارس الحصة | quota guard
from study_rag.retrieval import build_session_index, format_sources  # فهرس الزائر | visitor index

ALL_FILES = "(all files)"  # كل ملفات الزائر | all of this visitor's files


def app_config() -> Config:  # إعدادات النشر | deployment settings
    return Config(data_dir="data", output_dir="outputs", index_dir="chroma_db")


def drop_session(session) -> None:  # امسح فهرس الزائر لما يمشي | delete a visitor's index when they leave
    if session and session.get("vs") is not None:
        try:
            session["vs"].delete_collection()
        except Exception:  # ممكن يكون اتمسح | it may already be gone
            pass


def build_demo(cfg: Optional[Config] = None):  # ابنِ الواجهة | build the UI
    cfg = cfg or app_config()
    if not os.environ.get("GOOGLE_API_KEY"):
        load_api_key()
    Path(cfg.output_dir).mkdir(parents=True, exist_ok=True)
    embeddings = build_embeddings(cfg)
    llm = build_llm(cfg)

    def status() -> str:  # حالة الحصة | quota status
        return "🧮 " + get_guard(cfg, cfg.llm_model).status()

    def upload(paths, session):  # ملفات الزائر ده بس | this visitor's files only
        files = dict(session["paths"]) if session else {}
        for p in paths or []:
            src = Path(p if isinstance(p, str) else p.name)
            if src.suffix.lower() == ".pdf":
                files[src.name] = str(src)
        if not files:
            return "📂 Upload a PDF to start.", gr.update(), session
        try:
            vs, names, count = build_session_index(files.values(), cfg, embeddings)
        except ValueError as e:  # رسالة آمنة للمستخدم | a message that is safe to show
            return f"⚠️ {e}", gr.update(), session
        except Exception:  # من غير تفاصيل داخلية | no internal details
            return "⚠️ Could not index the files. Please try again later.", gr.update(), session
        assistant = StudyAssistant(cfg, vs, llm, files=names)
        if session:  # احتفظ بالمحادثة وامسح الفهرس القديم | keep the chat, drop the old index
            assistant.memory = session["assistant"].memory
            drop_session(session)
        session = {"paths": files, "vs": vs, "assistant": assistant}
        message = f"📂 Indexed {len(names)} file(s), {count} chunks"
        return message, gr.update(choices=[ALL_FILES] + names, value=ALL_FILES), session

    def ask(question, file_choice, transcript, session):  # سؤال في ملفات الزائر | ask within the visitor's files
        if not question or not question.strip():
            return transcript, "", status(), ""
        if not session:
            return (transcript or "") + "\n\n⚠️ Upload at least one PDF first.\n", "", status(), question
        file = None if file_choice in (None, ALL_FILES) else file_choice
        r = session["assistant"].ask(question.strip(), file=file)
        turn = f"**You:** {question.strip()}\n\n**Assistant:** {r['answer']}\n\n---\n\n"
        sources = ("📚 **Sources:** " + format_sources(r["sources"])) if r["sources"] else ""
        return (transcript or "") + turn, sources, status(), ""

    def reset(session):  # محادثة جديدة | new conversation
        if session:
            session["assistant"].reset()
        return "", "", status()

    with gr.Blocks(title="English Study RAG Assistant", delete_cache=(3600, 3600)) as demo:
        gr.Markdown("# 🎓 English Study RAG Assistant\nUpload **your own** PDFs and ask about them. Only your session searches them. Every answer cites the **file and page**. Please do not upload sensitive documents.")
        with gr.Row():
            with gr.Column(scale=1):
                files_in = gr.File(label="Upload PDF file(s)", file_count="multiple", file_types=[".pdf"])
                index_msg = gr.Markdown(value="📂 Upload a PDF to start.")
                file_dd = gr.Dropdown(choices=[ALL_FILES], value=ALL_FILES, label="Restrict to one file")
                status_md = gr.Markdown(value=status)
                reset_btn = gr.Button("New conversation")
            with gr.Column(scale=2):
                transcript = gr.Markdown(value="")
                question = gr.Textbox(label="Your question", placeholder="e.g. What is k-fold cross-validation?", lines=2)
                ask_btn = gr.Button("Ask", variant="primary")
                sources_md = gr.Markdown(value="")
        session = gr.State(None, time_to_live=3600, delete_callback=drop_session)  # لكل زائر نسخته | one per visitor
        ask_inputs = [question, file_dd, transcript, session]
        ask_outputs = [transcript, sources_md, status_md, question]
        ask_btn.click(ask, ask_inputs, ask_outputs)
        question.submit(ask, ask_inputs, ask_outputs)
        reset_btn.click(reset, [session], [transcript, sources_md, status_md])
        files_in.upload(upload, [files_in, session], [index_msg, file_dd, session])
    return demo


demo = build_demo()  # متغير على مستوى الملف عشان Hugging Face يلاقيه

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)), max_file_size="20mb", ssr_mode=False)
