import json  # JSON | JSON
from types import SimpleNamespace  # رد وهمي | a fake reply

import pandas as pd  # الجداول | tables
import pytest  # أدوات الاختبار | test tools
from langchain_core.documents import Document  # كائن المستند | document object
from langchain_core.language_models.fake_chat_models import FakeListChatModel  # موديل وهمي | a fake chat model

from helpers import DOCS, isolated_cfg  # أدوات الاختبار المشتركة | shared test helpers
from study_rag.evaluation import build_hand_items, format_rate, locate_pages, make_item, page_hit, parse_batch_grades, readme_metrics, run_eval, wilson_interval  # أدوات التقييم | evaluation tools
from study_rag.quota import QuotaGuard, days_needed, get_guard, judge_calls_for, note_quota_error  # أدوات الحصة | quota tools


class FailingChat(FakeListChatModel):  # موديل بيفشل بعد ما الحارس يعدّ النداء | a model that fails after the guard counted the call
    def _call(self, *args, **kwargs):  # النداء الفعلي | the real call
        raise RuntimeError("503 UNAVAILABLE")  # فشل مؤقت | a temporary failure


class FakeQA:  # chain وهمي بيستهلك من حارس الإجابة | a fake chain that spends from the answer guard
    def __init__(self, guard):  # التهيئة | initializer
        self.guard, self.calls = guard, 0  # الحارس والعدّاد | the guard and the counter

    def invoke(self, inputs, config=None):  # نداء وهمي | a fake call
        self.guard.consume(1)  # استهلك نداء | spend a call
        self.calls += 1  # زوّد | increment
        return {"result": "Plants turn light into sugar.", "source_documents": [DOCS[0]]}  # رد ثابت | a fixed reply


class FakeJudge:  # مصحّح وهمي بيعدّ نداءاته | a fake grader that counts its calls
    def __init__(self, guard, error=None):  # التهيئة | initializer
        self.guard, self.error, self.calls = guard, error, 0  # الحارس والخطأ والعدّاد | the guard, the error and the counter

    def invoke(self, prompt):  # نداء تصحيح واحد للدفعة | one grading call for the batch
        self.guard.consume(1)  # استهلك نداء | spend a call
        self.calls += 1  # زوّد | increment
        if self.error:  # لو مطلوب خطأ | if an error is requested
            raise RuntimeError(self.error)  # ارفعه | raise it
        ids = [int(i) for i in __import__("re").findall(r"ITEM (\d+)", prompt)]  # أرقام العناصر | the item numbers
        return SimpleNamespace(content=json.dumps([{"id": i, "verdict": "CORRECT"} for i in ids]))  # كله صح | everything correct


def answerable_golden(n):  # أسئلة ليها إجابة في bio.pdf | answerable questions in bio.pdf
    return [make_item(i, "answerable", f"plants question {i}", "light into sugar", "bio.pdf", 0) for i in range(1, n + 1)]  # n سؤال | n questions


# ---------- failed calls and guards ----------
def test_failed_call_stays_counted(tmp_path):  # النداء الفاشل يفضل محسوب | a failed call stays counted
    guard = QuotaGuard("m", 20, 2, tmp_path / "q.json")  # حارس | a guard
    llm = FailingChat(responses=["x"], callbacks=[guard])  # موديل بيفشل | a failing model
    with pytest.raises(RuntimeError):  # الفشل متوقع | the failure is expected
        llm.invoke("hello")  # نداء بيفشل | a call that fails
    assert guard.used == 1  # اتعدّ لأن جوجل بتعدّ المحاولات | counted because Google counts attempts
    assert QuotaGuard("m", 20, 2, tmp_path / "q.json").used == 1  # واتحفظ على الدرايف | and saved to disk


def test_mark_exhausted_never_shows_more_than_the_budget(tmp_path):  # مفيش 20/18 | no 20/18
    g = QuotaGuard("m", 20, 2, tmp_path / "q.json")  # حارس | a guard
    g.mark_exhausted()  # علّم اليوم | mark the day
    assert g.used == g.budget == 18 and "used 18/18" in g.status()  # الاستهلاك = الميزانية | usage equals the budget


def test_daily_error_closes_only_the_failing_model(tmp_path):  # الخطأ يقفل الموديل المقصود بس | the error closes only the intended model
    cfg = isolated_cfg(tmp_path, judge_model="judge-m")  # موديل تصحيح منفصل | a separate grader
    assert note_quota_error(RuntimeError("RESOURCE_EXHAUSTED GenerateRequestsPerDay"), cfg, model="judge-m")  # خطأ المصحّح | the grader's error
    assert get_guard(cfg, "judge-m").remaining() == 0  # المصحّح اتقفل | the grader is closed
    assert get_guard(cfg, cfg.llm_model).remaining() == 18  # موديل الإجابة سليم | the answer model is untouched


def test_grader_can_have_its_own_limit(tmp_path):  # حد خاص بالمصحّح | the grader's own limit
    cfg = isolated_cfg(tmp_path, judge_model="judge-m", judge_request_limit=10)  # حد 10 | a limit of 10
    assert get_guard(cfg, "judge-m").budget == 8 and get_guard(cfg, cfg.llm_model).budget == 18  # ميزانيتين مختلفتين | two different budgets


# ---------- batch grading ----------
def test_judge_uses_one_call_per_batch(tmp_path):  # نداء واحد لكل دفعة | one call per batch
    cfg = isolated_cfg(tmp_path, judge_model="judge-m", judge_batch_size=2)  # دفعة من 2 | batches of two
    qa, judge = FakeQA(get_guard(cfg, cfg.llm_model)), FakeJudge(get_guard(cfg, "judge-m"))  # الوهميين | the fakes
    df, stopped = run_eval(qa, answerable_golden(5), cfg, judge_llm=judge, checkpoint=tmp_path / "c.jsonl", delay_s=0)  # شغّل | run
    assert not stopped and qa.calls == 5 and judge.calls == 3 == judge_calls_for(cfg, 5)  # 5 إجابات و3 نداءات تصحيح | five answers, three grading calls
    assert df["judge_correct"].tolist() == [True] * 5 and set(df["judge_model"]) == {"judge-m"}  # الكل اتصحح | all graded


def test_grader_quota_failure_keeps_answers_and_resumes(tmp_path):  # فشل المصحّح بيحفظ الإجابات ويكمل | grader failure keeps answers and resumes
    cfg = isolated_cfg(tmp_path, judge_model="judge-m", judge_batch_size=4)  # دفعة من 4 | batches of four
    ckpt, golden = tmp_path / "c.jsonl", answerable_golden(4)  # الملف والأسئلة | the file and the questions
    answer_guard, judge_guard = get_guard(cfg, cfg.llm_model), get_guard(cfg, "judge-m")  # الحارسين | the guards
    qa = FakeQA(answer_guard)  # الإجابة | the answering fake
    df1, stopped1 = run_eval(qa, golden, cfg, judge_llm=FakeJudge(judge_guard, "429 RESOURCE_EXHAUSTED GenerateRequestsPerDay"), checkpoint=ckpt, delay_s=0)  # اليوم الأول والمصحّح بيفشل | day one with a failing grader
    assert stopped1 and qa.calls == 4 and df1["judge_correct"].isna().all()  # الإجابات اتحفظت من غير تصحيح | answers saved ungraded
    assert judge_guard.remaining() == 0 and answer_guard.remaining() == 18 - 4  # المصحّح اتقفل والإجابة سليمة | grader closed, answer budget intact
    judge_guard.set_used(0)  # يوم جديد | a new day
    df2, stopped2 = run_eval(qa, golden, cfg, judge_llm=FakeJudge(judge_guard), checkpoint=ckpt, delay_s=0)  # اليوم التاني | day two
    assert not stopped2 and qa.calls == 4 and df2["judge_correct"].tolist() == [True] * 4  # من غير إعادة إجابات | with no new answers


def test_new_grader_model_regrades_without_new_answers(tmp_path):  # تغيير المصحّح يعيد التصحيح بس | a new grader only regrades
    ckpt, golden = tmp_path / "c.jsonl", answerable_golden(2)  # الملف والأسئلة | the file and the questions
    cfg_a = isolated_cfg(tmp_path, judge_model="judge-a")  # مصحّح أ | grader a
    qa = FakeQA(get_guard(cfg_a, cfg_a.llm_model))  # الإجابة | the answering fake
    run_eval(qa, golden, cfg_a, judge_llm=FakeJudge(get_guard(cfg_a, "judge-a")), checkpoint=ckpt, delay_s=0)  # صحّح بـ a | grade with a
    cfg_b = isolated_cfg(tmp_path, judge_model="judge-b")  # مصحّح ب | grader b
    df, _ = run_eval(qa, golden, cfg_b, judge_llm=FakeJudge(get_guard(cfg_b, "judge-b")), checkpoint=ckpt, delay_s=0)  # صحّح بـ b | grade with b
    assert qa.calls == 2 and set(df["judge_model"]) == {"judge-b"}  # الإجابات ما اتعادتش | answers were not redone


def test_parse_batch_grades_handles_fences_and_garbage():  # قراءة تقديرات الدفعة | reading batch grades
    fenced = '```json\n[{"id": 1, "verdict": "CORRECT"}, {"id": 2, "verdict": "incorrect"}]\n```'  # رد بأسوار | a fenced reply
    assert parse_batch_grades(fenced, [1, 2]) == {1: True, 2: False}  # اتقرا | parsed
    assert parse_batch_grades('noise {"id": 3, "verdict": "CORRECT"} noise', [3, 4]) == {3: True}  # بديل التعابير | the regex fallback
    assert parse_batch_grades("nothing useful", [1]) == {}  # مفيش تقدير | no grade


# ---------- hand-written questions ----------
PAGES = [  # صفحات تجريبية | sample pages
    Document(page_content="k-fold cross-validation uses five or ten folds.", metadata={"source": "a.pdf", "page": 3}),  # صفحة 3 | page 3
    Document(page_content="The bootstrap samples with replacement.", metadata={"source": "a.pdf", "page": 7}),  # صفحة 7 | page 7
    Document(page_content="Sampling with replacement again.", metadata={"source": "a.pdf", "page": 9}),  # صفحة 9 | page 9
]  # نهاية القائمة | end of the list


def test_locate_pages_ignores_case_and_punctuation():  # البحث عن الصفحة | finding the page
    assert locate_pages(PAGES, "a.pdf", ["K-Fold Cross-Validation"]) == [3]  # لقاها | found it
    assert locate_pages(PAGES, "a.pdf", ["with replacement"]) == [7, 9]  # صفحتين | two pages
    assert locate_pages(PAGES, "b.pdf", ["bootstrap"]) == []  # ملف تاني | another file


def test_build_hand_items_reports_problems_and_keeps_ids_stable():  # بناء الأسئلة اليدوية | building the hand-written items
    answerable = [{"query": "q1", "answer": "a", "file": "a.pdf", "find": ["five or ten folds"]}, {"query": "q2", "answer": "a", "file": "a.pdf", "find": ["not in the file"]}, {"query": "q3", "answer": "a", "file": "a.pdf", "find": ["with replacement"]}]  # ثلاثة أسئلة | three questions
    items, problems, warnings = build_hand_items(PAGES, answerable, [{"query": "u1", "absent": ["bootstrap"]}])  # ابنِ | build
    assert [i["id"] for i in items] == [1, 3, 51]  # ترقيم ثابت رغم السؤال المتخطّى | stable ids despite the skipped question
    assert len(problems) == 1 and items[1]["expected_page"] == 7 and items[1]["alt_pages"] == [9]  # مشكلة وصفحات بديلة | one problem and alternative pages
    assert any("bootstrap" in w for w in warnings)  # تحذير إن الإجابة ممكن تكون موجودة | a warning that the answer may exist


def test_page_hit_accepts_alternative_pages():  # الصفحات البديلة | alternative pages
    item = make_item(1, "answerable", "q", "a", "a.pdf", 7, alt_pages=[9])  # عنصر | an item
    assert page_hit(item, {("a.pdf", 9)}) and page_hit(item, {("a.pdf", 7)}) and not page_hit(item, {("a.pdf", 3)})  # القاعدة | the rule


# ---------- numbers with their n ----------
def test_wilson_interval_is_wide_for_tiny_samples():  # العينة الصغيرة فترتها واسعة | a tiny sample has a wide interval
    lo3, hi3 = wilson_interval(3, 3)  # 3 من 3 | three of three
    lo30, hi30 = wilson_interval(30, 30)  # 30 من 30 | thirty of thirty
    assert lo3 < 0.5 < hi3 + 0.5 and (hi3 - lo3) > (hi30 - lo30) and lo30 > 0.85  # الفرق واضح | the difference is clear
    assert wilson_interval(0, 0) == (0.0, 1.0)  # مفيش عينة | no sample


def test_readme_metrics_show_n_for_every_rate():  # كل نسبة معاها n | every rate carries its n
    df = pd.DataFrame([  # جدول تجريبي | a sample table
        {"type": "answerable", "refused": False, "retrieval_hit": True, "judge_correct": True, "error": ""},  # صح | correct
        {"type": "answerable", "refused": False, "retrieval_hit": False, "judge_correct": False, "error": ""},  # غلط | wrong
        {"type": "unanswerable", "refused": True, "retrieval_hit": None, "judge_correct": None, "error": ""},  # رفض صح | right refusal
        {"type": "answerable", "refused": False, "retrieval_hit": None, "judge_correct": None, "error": "boom"},  # فشل | failed
    ])  # نهاية الجدول | end of the table
    m = readme_metrics(df, judge_model="judge-m")  # المقاييس | the metrics
    assert m["retrieval_hit"].startswith("0.500 (1/2,") and "judge-m" in m["judge_correct"] and m["refusal_acc"].startswith("1.000 (1/1,")  # n ظاهر | n is shown
    assert "1 failed with an error" in m["questions"] and format_rate(0, 0).startswith("n/a")  # الأخطاء ظاهرة | errors are shown


def test_days_needed_counts_both_models(tmp_path):  # الأيام اللازمة | the days needed
    cfg = isolated_cfg(tmp_path, judge_model="judge-m")  # موديلين | two models
    assert days_needed(cfg, 30, 4) == 2  # 30 إجابة على 18 في اليوم | 30 answers at 18 per day
    assert days_needed(cfg, 10, 40) == 3  # المصحّح هو الأطول | the grader is the longer one
    assert days_needed(isolated_cfg(tmp_path), 10, 10) == 2  # ميزانية واحدة | a shared budget
