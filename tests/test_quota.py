import json  # JSON | JSON

import pandas as pd  # الجداول | tables

from helpers import DOCS, isolated_cfg, make_vs  # أدوات الاختبار المشتركة | shared test helpers
from study_rag.evaluation import make_item, retrieval_only_eval, run_eval, summarize_retrieval  # أدوات التقييم | evaluation tools
from study_rag.quota import QuotaExceeded, QuotaGuard, can_afford, estimate_calls, get_guard, is_daily_quota_error, is_quota_error, note_quota_error  # أدوات الحصة | quota tools


# ---------- the guard ----------
def test_guard_stops_at_the_budget(tmp_path):  # الحارس بيوقف عند الميزانية | the guard stops at the budget
    g = QuotaGuard("m", limit=5, reserve=2, state_path=tmp_path / "q.json")  # ميزانية 3 | a budget of 3
    for _ in range(3):  # 3 نداءات | three calls
        g.on_chat_model_start({}, [])  # كل نداء بيتعدّ | each call is counted
    assert g.remaining() == 0 and g.used == 3  # الميزانية خلصت | the budget is gone
    try:  # النداء الرابع | the fourth call
        g.on_chat_model_start({}, [])  # لازم يترفض | must be refused
        raised = False  # ما رفعش | no error
    except QuotaExceeded:  # المتوقع | expected
        raised = True  # رفع الخطأ | raised
    assert raised and g.used == 3  # ومفيش استهلاك زيادة | and nothing extra was used


def test_check_does_not_consume(tmp_path):  # الفحص ما بيستهلكش | checking does not consume
    g = QuotaGuard("m", limit=5, reserve=2, state_path=tmp_path / "q.json")  # حارس | a guard
    g.check(3)  # ميزانية 3 تكفي | a budget of 3 is enough
    assert g.used == 0  # ومفيش استهلاك | nothing was used


def test_guard_persists_across_instances(tmp_path):  # العدّاد بيتحفظ | the counter persists
    path = tmp_path / "q.json"  # ملف الحالة | the state file
    QuotaGuard("m", 20, 2, path).consume(4)  # حارس استهلك 4 | a guard that used 4
    assert QuotaGuard("m", 20, 2, path).used == 4  # حارس جديد بيقرا نفس العدد | a new guard reads the same count


def test_guard_resets_on_a_new_day(tmp_path):  # يوم جديد = صفر | a new day starts from zero
    path = tmp_path / "q.json"  # ملف الحالة | the state file
    path.write_text(json.dumps({"day": "2000-01-01", "used": {"m": 99}}))  # حالة قديمة | an old state
    assert QuotaGuard("m", 20, 2, path).used == 0  # اتصفّر | it was reset


def test_models_are_counted_separately(tmp_path):  # كل موديل بعدّاده | each model has its own counter
    path = tmp_path / "q.json"  # ملف الحالة | the state file
    QuotaGuard("a", 20, 2, path).consume(5)  # موديل a | model a
    assert QuotaGuard("b", 20, 2, path).used == 0  # موديل b ما اتأثرش | model b is unaffected


def test_mark_exhausted_empties_the_budget(tmp_path):  # تعليم اليوم كمنتهي | marking the day as used up
    g = QuotaGuard("m", 20, 2, tmp_path / "q.json")  # حارس | a guard
    g.mark_exhausted()  # علّم اليوم | mark the day
    assert g.remaining() == 0  # الميزانية صفر | the budget is zero


def test_status_mentions_remaining_and_reset(tmp_path):  # سطر الحالة | the status line
    text = QuotaGuard("m", 20, 2, tmp_path / "q.json").status()  # الحالة | the status
    assert "remaining 18" in text and "resets in" in text  # فيه المتبقي والتجديد | has remaining and reset


# ---------- estimates ----------
def test_estimate_calls(tmp_path):  # تقدير النداءات | call estimates
    assert estimate_calls(isolated_cfg(tmp_path)) == 1  # stuff | stuff
    assert estimate_calls(isolated_cfg(tmp_path), chat=True) == 1  # أول دور | first turn
    assert estimate_calls(isolated_cfg(tmp_path), chat=True, has_history=True) == 2  # متابعة | follow-up
    assert estimate_calls(isolated_cfg(tmp_path, chain_type="map_reduce")) == 5  # k + 1 | k + 1
    assert estimate_calls(isolated_cfg(tmp_path, chain_type="refine")) == 4  # k | k
    assert estimate_calls(isolated_cfg(tmp_path, retrieval_mode="self_query")) == 2  # +1 | plus one
    assert estimate_calls(isolated_cfg(tmp_path, retrieval_mode="compression")) == 5  # +k | plus k


def test_can_afford_adds_answer_and_judge_for_one_model(tmp_path):  # الجمع لنفس الموديل | summing for the same model
    cfg = isolated_cfg(tmp_path, daily_request_limit=5, quota_reserve=2)  # ميزانية 3 | a budget of 3
    assert can_afford(cfg, 1, 1) and can_afford(cfg, 2, 1)  # 2 و3 يكفوا | 2 and 3 fit
    assert not can_afford(cfg, 2, 2)  # 4 لا | 4 does not fit


# ---------- error detection ----------
def test_quota_error_detection():  # كشف أخطاء الحصة | detecting quota errors
    assert is_quota_error(RuntimeError("429 RESOURCE_EXHAUSTED"))  # خطأ حصة | a quota error
    assert is_quota_error(QuotaExceeded("budget"))  # خطأ الحارس | the guard's error
    assert not is_quota_error(ValueError("bad value"))  # مش خطأ حصة | not a quota error
    assert is_daily_quota_error(RuntimeError("GenerateRequestsPerDayPerProjectPerModel-FreeTier"))  # حد يومي | a daily limit
    assert not is_daily_quota_error(RuntimeError("RESOURCE_EXHAUSTED per minute"))  # حد في الدقيقة | a per-minute limit


def test_daily_quota_error_marks_the_day_exhausted(tmp_path):  # الحد اليومي يقفل اليوم | a daily error closes the day
    cfg = isolated_cfg(tmp_path)  # إعدادات معزولة | isolated settings
    assert note_quota_error(RuntimeError("RESOURCE_EXHAUSTED GenerateRequestsPerDay"), cfg)  # خطأ حصة | a quota error
    assert get_guard(cfg, cfg.llm_model).remaining() == 0  # الميزانية صفر | the budget is zero


# ---------- evaluation ----------
def test_retrieval_only_eval_measures_hit_and_diversity(tmp_path):  # تقييم الاسترجاع | retrieval evaluation
    cfg = isolated_cfg(tmp_path, retrieval_mode="similarity", k=2)  # إعدادات | settings
    golden = [make_item(1, "answerable", "how do plants make sugar from light", "", "bio.pdf", 0)]  # سؤال متوقع من bio | a question expected from bio
    df, stopped = retrieval_only_eval(make_vs(tmp_path), cfg, golden)  # من غير توليد | no generation
    summary = summarize_retrieval(df)  # المقاييس | the metrics
    assert not stopped and summary["retrieval_hit"] == 1.0 and summary["diversity"] == 1.0  # صح ومتنوع | right and diverse
    assert get_guard(cfg, cfg.llm_model).used == 0  # مفيش نداءات توليد | no generation calls


class FakeQA:  # chain وهمي بيستهلك من الحارس | a fake chain that spends from the guard
    def __init__(self, guard):  # التهيئة | initializer
        self.guard = guard  # الحارس | the guard
        self.calls = 0  # عدد النداءات | number of calls

    def invoke(self, inputs, config=None):  # نداء وهمي | a fake call
        self.guard.consume(1)  # استهلك نداء | spend a call
        self.calls += 1  # زوّد | increment
        return {"result": "Some answer", "source_documents": [DOCS[0]]}  # رد ثابت | a fixed reply


def test_run_eval_pauses_and_resumes(tmp_path):  # التوقف والاستكمال | pause and resume
    cfg = isolated_cfg(tmp_path, daily_request_limit=5, quota_reserve=2)  # ميزانية 3 | a budget of 3
    guard = get_guard(cfg, cfg.llm_model)  # الحارس | the guard
    golden = [make_item(i, "unanswerable", f"question {i}", "I don't know") for i in range(1, 6)]  # 5 أسئلة | five questions
    ckpt = tmp_path / "ckpt.jsonl"  # ملف التقدم | the progress file
    qa = FakeQA(guard)  # الـ chain الوهمي | the fake chain
    df1, stopped1 = run_eval(qa, golden, cfg, checkpoint=ckpt, delay_s=0)  # اليوم الأول | day one
    assert stopped1 and len(df1) == 3 and qa.calls == 3  # وقف بعد 3 | stopped after 3
    guard.set_used(0)  # يوم جديد | a new day
    df2, stopped2 = run_eval(qa, golden, cfg, checkpoint=ckpt, delay_s=0)  # اليوم التاني | day two
    assert not stopped2 and len(df2) == 5 and qa.calls == 5  # كمّل التنين الباقيين بس | only the remaining two ran


def test_checkpoint_is_ignored_for_other_settings(tmp_path):  # إعدادات تانية = نتايج جديدة | other settings mean fresh results
    ckpt = tmp_path / "ckpt.jsonl"  # ملف التقدم | the progress file
    golden = [make_item(1, "unanswerable", "question 1", "I don't know")]  # سؤال | a question
    cfg_a = isolated_cfg(tmp_path, k=4)  # إعدادات أ | settings a
    qa = FakeQA(get_guard(cfg_a, cfg_a.llm_model))  # chain وهمي | a fake chain
    run_eval(qa, golden, cfg_a, checkpoint=ckpt, delay_s=0)  # شغّل بـ k=4 | run with k=4
    run_eval(qa, golden, isolated_cfg(tmp_path, k=3), checkpoint=ckpt, delay_s=0)  # شغّل بـ k=3 | run with k=3
    assert qa.calls == 2  # اتعاد لأن الإعدادات اختلفت | rerun because settings differ


def test_checkpoint_is_ignored_when_the_question_changed(tmp_path):  # سؤال اتعدّل = إعادة | an edited question is rerun
    ckpt = tmp_path / "ckpt.jsonl"  # ملف التقدم | the progress file
    cfg = isolated_cfg(tmp_path)  # إعدادات | settings
    qa = FakeQA(get_guard(cfg, cfg.llm_model))  # chain وهمي | a fake chain
    run_eval(qa, [make_item(1, "unanswerable", "old question", "I don't know")], cfg, checkpoint=ckpt, delay_s=0)  # السؤال القديم | the old question
    run_eval(qa, [make_item(1, "unanswerable", "new question", "I don't know")], cfg, checkpoint=ckpt, delay_s=0)  # نفس الـ id وسؤال جديد | same id, new question
    assert qa.calls == 2  # اتعاد | it was rerun
