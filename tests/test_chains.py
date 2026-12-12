from langchain_core.language_models.fake_chat_models import FakeListChatModel  # موديل شات وهمي | a fake chat model

from helpers import FILES, isolated_cfg, make_vs  # أدوات الاختبار المشتركة | shared test helpers
from study_rag.assistant import NOT_FOUND_TEXT, QUOTA_TEXT, StudyAssistant, build_memory, build_qa_chain  # أدوات المساعد | assistant tools
from study_rag.quota import get_guard  # حارس الحصة | the quota guard
from study_rag.retrieval import build_retriever  # الـ retriever | the retriever


def make_assistant(tmp_path, replies, **cfg_kw):  # ابنِ مساعد بموديل وهمي | build an assistant with a fake model
    cfg = isolated_cfg(tmp_path, retrieval_mode="similarity", k=2, **cfg_kw)  # إعدادات معزولة | isolated settings
    return StudyAssistant(cfg, make_vs(tmp_path), FakeListChatModel(responses=replies), files=FILES)  # المساعد | the assistant


def test_retrieval_qa_returns_result_and_sources(tmp_path):  # RetrievalQA | RetrievalQA
    cfg = isolated_cfg(tmp_path, retrieval_mode="similarity", k=2)  # إعدادات | settings
    llm = FakeListChatModel(responses=["Plants make sugar from light."])  # رد جاهز | a canned reply
    qa = build_qa_chain(llm, build_retriever(make_vs(tmp_path), cfg), cfg)  # الـ chain | the chain
    out = qa.invoke({"query": "how do plants make sugar from light"})  # شغّلها | run it
    assert out["result"] == "Plants make sugar from light."  # مفتاح result | key result
    assert len(out["source_documents"]) == 2  # المصادر رجعت | sources returned


def test_answer_has_sources(tmp_path):  # إجابة بمصادر | an answer with sources
    a = make_assistant(tmp_path, ["Plants turn light into sugar."])  # رد جاهز | a canned reply
    r = a.ask("how do plants make sugar from light")  # اسأل | ask
    assert not r["refused"] and r["error_detail"] == ""  # مفيش رفض ولا خطأ | no refusal, no error
    assert any(s["file"] == "bio.pdf" for s in r["sources"])  # الملف الصح في المصادر | the right file in sources


def test_i_dont_know_becomes_refusal(tmp_path):  # الرفض | refusal
    a = make_assistant(tmp_path, ["I don't know"])  # الموديل قال مش عارف | the model says it doesn't know
    r = a.ask("who won the world cup")  # سؤال بعيد | an unrelated question
    assert r["refused"] and r["sources"] == []  # رفض من غير مصادر | refusal with no sources
    assert r["answer"] == NOT_FOUND_TEXT["English"]  # رسالة الرفض | the refusal message


def test_follow_up_is_rewritten_into_standalone_question(tmp_path):  # السؤال المستقل | the standalone question
    a = make_assistant(tmp_path, ["Plants turn light into sugar.", "What do plants make from light?", "Sugar."])  # إجابة ثم إعادة صياغة ثم إجابة | answer, rewrite, answer
    a.ask("how do plants make sugar from light")  # الدور الأول: نداء واحد | turn one: one call
    r = a.ask("and what do they make?")  # الدور التاني: نداءين | turn two: two calls
    assert r["generated_question"] == "What do plants make from light?"  # السؤال المستقل | the standalone question
    assert r["answer"] == "Sugar."  # الإجابة | the answer


def test_window_memory_keeps_only_k_turns(tmp_path):  # ذاكرة النافذة | window memory
    replies = ["A1", "Q2", "A2", "Q3", "A3"]  # 1 + 2 + 2 نداءات | 1 + 2 + 2 calls
    a = make_assistant(tmp_path, replies, memory_type="window", memory_k=1)  # نافذة دور واحد | a one-turn window
    for q in ["first question", "second question", "third question"]:  # 3 أدوار | three turns
        a.ask(q)  # اسأل | ask
    assert len(a.history()) == 2  # رسالتين (سؤال وإجابة) بس | only two messages (one turn)


def test_reset_clears_memory(tmp_path):  # مسح الذاكرة | clearing memory
    a = make_assistant(tmp_path, ["A1"])  # رد واحد | one reply
    a.ask("first question")  # اسأل | ask
    assert a.history()  # فيه تاريخ | there is history
    a.reset()  # امسح | reset
    assert a.history() == []  # فاضي | empty


def test_buffer_and_window_memory_build_from_config(tmp_path):  # بناء الذاكرة | building memory
    llm = FakeListChatModel(responses=["x"])  # موديل وهمي | a fake model
    cfg_b, cfg_w = isolated_cfg(tmp_path, memory_type="buffer"), isolated_cfg(tmp_path, memory_type="window")  # إعدادات | settings
    assert type(build_memory(cfg_b, llm)).__name__ == "ConversationBufferMemory"  # buffer | buffer
    assert type(build_memory(cfg_w, llm)).__name__ == "ConversationBufferWindowMemory"  # window | window


def test_errors_are_reported_not_raised(tmp_path):  # الأخطاء بتتسجّل | errors are reported
    cfg = isolated_cfg(tmp_path, retrieval_mode="similarity")  # إعدادات معزولة | isolated settings
    a = StudyAssistant(cfg, None, FakeListChatModel(responses=["x"]), files=[])  # فهرس ناقص عمداً | a deliberately missing index
    r = a.ask("anything")  # اسأل | ask
    assert r["error_detail"] != "" and r["answer"] != "" and not r["quota_exceeded"]  # رسالة وسبب | a message and a cause
    assert a.history() == []  # الخطأ ما اتحفظش | the error was not saved


def test_assistant_stops_cleanly_when_the_budget_is_used_up(tmp_path):  # توقف نضيف عند انتهاء الميزانية | a clean stop when the budget is gone
    cfg = isolated_cfg(tmp_path, retrieval_mode="similarity", k=2, daily_request_limit=3, quota_reserve=2)  # ميزانية 1 | a budget of 1
    guard = get_guard(cfg, cfg.llm_model)  # الحارس | the guard
    llm = FakeListChatModel(responses=["Plants turn light into sugar.", "unused", "unused"], callbacks=[guard])  # موديل وهمي متوصّل بالحارس | a fake model wired to the guard
    a = StudyAssistant(cfg, make_vs(tmp_path), llm, files=FILES)  # المساعد | the assistant
    first = a.ask("how do plants make sugar from light")  # نداء واحد | one call
    assert first["error_detail"] == "" and guard.used == 1  # اتعدّ | counted
    second = a.ask("and what do they make?")  # محتاج نداءين والميزانية صفر | needs two calls with a budget of zero
    assert second["quota_exceeded"] and second["answer"] == QUOTA_TEXT["English"]  # رسالة الميزانية | the budget message
    assert guard.used == 1 and len(a.history()) == 2  # مفيش استهلاك ولا تغيير في الذاكرة | nothing spent and memory unchanged
