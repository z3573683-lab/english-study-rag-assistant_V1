import json  # حفظ العدّاد | saving the counter
import logging  # تسجيل | logging
from datetime import datetime, timedelta, timezone  # التواريخ | dates
from pathlib import Path  # المسارات | paths
from typing import Dict, Optional  # أنواع البيانات | type hints

from langchain_core.callbacks import BaseCallbackHandler  # أساس الحارس | base class of the guard

from .config import Config  # الإعدادات | config

log = logging.getLogger(__name__)  # مسجّل هذا الملف | this file's logger


class QuotaExceeded(RuntimeError):  # بيتطلع لما الميزانية تخلص | raised when the budget is used up
    pass  # من غير إضافات | nothing extra


def pacific_now() -> datetime:  # الوقت بتوقيت المحيط الهادي (جوجل بتجدد الحصة عنده) | Pacific time (Google resets quotas there)
    try:  # جرّب المنطقة الزمنية | try the time zone
        from zoneinfo import ZoneInfo  # المناطق الزمنية | time zones
        return datetime.now(ZoneInfo("America/Los_Angeles"))  # الوقت الحالي | current time
    except Exception:  # لو المنطقة مش متاحة | if unavailable
        return datetime.now(timezone(timedelta(hours=-8)))  # تقدير ثابت | a fixed estimate


def is_quota_error(e: BaseException) -> bool:  # هل الخطأ عن الحصة؟ | is the error about quota?
    if isinstance(e, QuotaExceeded):  # خطأ الحارس | the guard's own error
        return True  # أيوه | yes
    text = repr(e).lower()  # نص الخطأ | the error text
    return "resource_exhausted" in text or "quota" in text or "rate limit" in text  # علامات الحصة | quota markers


def is_daily_quota_error(e: BaseException) -> bool:  # هل هو الحد اليومي بالذات؟ | is it the daily limit specifically?
    text = repr(e).lower()  # نص الخطأ | the error text
    return "perday" in text or "per day" in text  # علامات الحد اليومي | daily-limit markers


class QuotaGuard(BaseCallbackHandler):  # بيعدّ نداءات الموديل ويوقف عند الحد | counts model calls and stops at the limit
    raise_error = True  # خلّي LangChain يرفع الخطأ بدل ما يبلعه | make LangChain re-raise instead of swallowing

    def __init__(self, model: str, limit: int, reserve: int = 2, state_path: Optional[Path] = None):  # التهيئة | initializer
        self.model = model  # اسم الموديل | the model name
        self.limit = int(limit)  # الحد اليومي | the daily limit
        self.reserve = int(reserve)  # هامش الأمان | the safety margin
        self.state_path = Path(state_path) if state_path else None  # ملف الحفظ | the save file
        self._day = self._today()  # تاريخ العدّاد | the counter's date
        self._used = 0  # المستهلك | calls used
        self._load()  # اقرأ المحفوظ | read the saved state

    @staticmethod  # دالة ثابتة | a static method
    def _today() -> str:  # تاريخ اليوم بتوقيت المحيط الهادي | today's date in Pacific time
        return pacific_now().date().isoformat()  # بصيغة ISO | in ISO format

    def _read(self) -> Dict:  # اقرأ ملف الحالة | read the state file
        if self.state_path and self.state_path.exists():  # لو الملف موجود | if the file exists
            try:  # جرّب القراءة | try reading
                return json.loads(self.state_path.read_text())  # المحتوى | the content
            except Exception:  # ملف تالف | a corrupt file
                log.warning("quota state file unreadable, starting from zero")  # تحذير | warning
        return {}  # حالة فاضية | an empty state

    def _load(self) -> None:  # حمّل عدّاد اليوم | load today's counter
        state = self._read()  # الحالة المحفوظة | the saved state
        if state.get("day") == self._day:  # لو نفس اليوم | if it is the same day
            self._used = int(state.get("used", {}).get(self.model, 0))  # استهلاك الموديل | this model's usage
        else:  # يوم جديد | a new day
            self._used = 0  # ابدأ من صفر | start from zero

    def _save(self) -> None:  # احفظ العدّاد | save the counter
        if not self.state_path:  # لو مفيش ملف | if there is no file
            return  # مفيش حفظ | nothing to save
        state = self._read()  # الحالة الحالية | the current state
        if state.get("day") != self._day:  # يوم جديد | a new day
            state = {"day": self._day, "used": {}}  # حالة جديدة | a fresh state
        state.setdefault("used", {})[self.model] = self._used  # سجّل استهلاك الموديل | record this model's usage
        self.state_path.parent.mkdir(parents=True, exist_ok=True)  # أنشئ المجلد | create the folder
        self.state_path.write_text(json.dumps(state))  # اكتب الملف | write the file

    def _roll(self) -> None:  # لو اليوم اتغير صفّر | reset when the day changes
        if self._today() != self._day:  # يوم جديد | a new day
            self._day = self._today()  # حدّث التاريخ | update the date
            self._used = 0  # صفّر | reset

    @property  # خاصية | a property
    def budget(self) -> int:  # الميزانية المتاحة فعلاً | the usable budget
        return max(0, self.limit - self.reserve)  # الحد ناقص الهامش | limit minus reserve

    @property  # خاصية | a property
    def used(self) -> int:  # المستهلك اليوم | calls used today
        self._roll()  # اتأكد من اليوم | make sure of the day
        return self._used  # العدد | the count

    def remaining(self) -> int:  # المتبقي اليوم | calls left today
        return max(0, self.budget - self.used)  # الميزانية ناقص المستهلك | budget minus used

    def check(self, needed: int = 1) -> None:  # اتأكد إن الميزانية تكفي من غير ما تستهلك | verify the budget without consuming
        if self.remaining() < needed:  # لو مش كفاية | if not enough
            raise QuotaExceeded(f"{self.model}: need {needed} call(s) but only {self.remaining()} left today ({self.status()})")  # خطأ واضح | a clear error

    def consume(self, n: int = 1) -> None:  # استهلك n نداء أو ارفع خطأ | spend n calls or raise
        self.check(n)  # اتأكد الأول | verify first
        self._used += n  # زوّد العدّاد | increment
        self._save()  # احفظ | save

    def on_chat_model_start(self, serialized, messages, **kwargs):  # بيتنادى قبل كل نداء chat | called before every chat call
        self.consume(1)  # استهلك نداء قبل الإرسال والنداء الفاشل يفضل محسوب لأن جوجل بتعدّ المحاولات | spend before sending; a failed call stays counted because Google counts attempts

    def on_llm_start(self, serialized, prompts, **kwargs):  # بيتنادى قبل كل نداء نصي | called before every text call
        self.consume(1)  # استهلك نداء | spend one call

    def set_used(self, n: int) -> None:  # اضبط المستهلك يدوياً | set usage by hand
        self._roll()  # اتأكد من اليوم | make sure of the day
        self._used = max(0, int(n))  # القيمة الجديدة | the new value
        self._save()  # احفظ | save

    def mark_exhausted(self) -> None:  # علّم إن اليوم خلص | mark the day as used up
        self.set_used(max(self.used, self.budget))  # الاستهلاك = الميزانية (مش الحد) فمفيش 20/18 | usage = the budget (not the limit) so no 20/18

    def resets_in(self) -> timedelta:  # الوقت لحد التجديد | time until the reset
        now = pacific_now()  # دلوقتي | now
        nxt = (now + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)  # منتصف الليل الجاي | the next midnight
        return nxt - now  # الفرق | the difference

    def status(self) -> str:  # سطر حالة مقروء | a readable status line
        hours, minutes = divmod(int(self.resets_in().total_seconds() // 60), 60)  # ساعات ودقايق | hours and minutes
        return f"{self.model}: used {self.used}/{self.budget} (limit {self.limit}, reserve {self.reserve}) | remaining {self.remaining()} | resets in {hours}h {minutes}m"  # الحالة | the status


_GUARDS: Dict = {}  # حارس لكل موديل | one guard per model


def state_path(cfg: Config) -> Path:  # مكان ملف العدّاد | where the counter file lives
    return Path(cfg.quota_file) if cfg.quota_file else Path(cfg.output_dir) / "quota_state.json"  # الافتراضي جوه output_dir | default inside output_dir


def limit_for(cfg: Config, model: str) -> int:  # الحد اليومي لموديل معين | the daily limit of one model
    is_judge = bool(cfg.judge_model) and model == cfg.judge_model and model != cfg.llm_model  # موديل تصحيح منفصل؟ | a separate grader model?
    if is_judge and cfg.judge_request_limit > 0:  # لو له حد خاص | if it has its own limit
        return cfg.judge_request_limit  # حد موديل التصحيح | the grader's limit
    return cfg.daily_request_limit  # الحد العام | the general limit


def get_guard(cfg: Config, model: str) -> QuotaGuard:  # هات حارس الموديل (نفس الكائن دايماً) | get the model's guard (always the same object)
    limit = limit_for(cfg, model)  # حد الموديل | the model's limit
    key = (model, str(state_path(cfg)), limit, cfg.quota_reserve)  # مفتاح التخزين | the cache key
    if key not in _GUARDS:  # لو لسه ما اتعملش | if not created yet
        _GUARDS[key] = QuotaGuard(model, limit, cfg.quota_reserve, state_path(cfg))  # اعمله | create it
    return _GUARDS[key]  # رجّعه | return it


def retrieval_calls(cfg: Config) -> int:  # نداءات الاسترجاع | model calls used by retrieval
    if cfg.retrieval_mode == "self_query":  # الـ LLM بيكتب الفلتر | the LLM writes the filter
        return 1  # نداء واحد | one call
    if cfg.retrieval_mode == "compression":  # الـ LLM بيضغط كل مقطع | the LLM compresses every chunk
        return cfg.k  # نداء لكل مقطع | one call per chunk
    return 0  # بحث من غير LLM | search without an LLM


def estimate_calls(cfg: Config, chat: bool = False, has_history: bool = False) -> int:  # قدّر نداءات سؤال واحد | estimate calls for one question
    if chat:  # محادثة | chat
        n = 1 + (1 if has_history else 0)  # إجابة + إعادة صياغة لو فيه تاريخ | answer + rewrite when there is history
    else:  # سؤال واحد من غير ذاكرة | a single-turn question
        n = {"stuff": 1, "map_reduce": cfg.k + 1, "refine": cfg.k}[cfg.chain_type]  # حسب نوع الـ chain | by chain type
    return n + retrieval_calls(cfg)  # زوّد نداءات الاسترجاع | add retrieval calls


def can_afford(cfg: Config, answer_calls: int, judge_calls: int = 0) -> bool:  # الميزانية تكفي؟ | is the budget enough?
    answer = get_guard(cfg, cfg.llm_model)  # حارس موديل الإجابة | the answer model's guard
    judge = get_guard(cfg, cfg.judge_model or cfg.llm_model)  # حارس موديل التصحيح | the grader's guard
    if answer is judge:  # نفس الموديل | the same model
        return answer.remaining() >= answer_calls + judge_calls  # الاتنين من نفس الميزانية | both come from one budget
    return answer.remaining() >= answer_calls and judge.remaining() >= judge_calls  # ميزانية لكل واحد | a budget for each


def note_quota_error(e: BaseException, cfg: Config, model: Optional[str] = None) -> bool:  # سجّل خطأ الحصة لو ده خطأ حصة | register a quota error
    if not is_quota_error(e):  # مش خطأ حصة | not a quota error
        return False  # تجاهل | ignore
    if is_daily_quota_error(e):  # جوجل بتقول الحد اليومي خلص | Google says the daily limit is gone
        get_guard(cfg, model or cfg.llm_model).mark_exhausted()  # علّم موديل الخطأ بس كمنتهي | mark only the failing model as used up
    return True  # ده خطأ حصة | it is a quota error


def judge_calls_for(cfg: Config, n_answers: int) -> int:  # نداءات التصحيح لعدد إجابات | grading calls for a number of answers
    if n_answers <= 0:  # مفيش إجابات | no answers
        return 0  # مفيش نداءات | no calls
    return -(-int(n_answers) // max(1, cfg.judge_batch_size))  # قسمة بتقريب لفوق | ceiling division


def days_needed(cfg: Config, answer_calls: int, judge_calls: int = 0) -> int:  # كام يوم تكفي الخطة؟ | how many days does a plan need?
    answer = get_guard(cfg, cfg.llm_model)  # حارس موديل الإجابة | the answer model's guard
    judge = get_guard(cfg, cfg.judge_model or cfg.llm_model)  # حارس موديل التصحيح | the grader's guard
    if answer is judge:  # نفس الموديل | the same model
        return max(1, -(-(answer_calls + judge_calls) // max(1, answer.budget)))  # الاتنين من ميزانية واحدة | both from one budget
    days_answer = -(-answer_calls // max(1, answer.budget))  # أيام الإجابة | days for answering
    days_judge = -(-judge_calls // max(1, judge.budget))  # أيام التصحيح | days for grading
    return max(1, days_answer, days_judge)  # الأطول هو اللي بيحدد | the longer one decides
