import re  # التعابير النمطية | regular expressions
import math  # حساب فترة الثقة | confidence-interval math
import json  # JSON | JSON
import time  # استراحة بين الطلبات | pause between requests
import random  # اختيار عشوائي ثابت | seeded random choice
import hashlib  # البصمات | hashing
import logging  # تسجيل الأخطاء | logging
from pathlib import Path  # المسارات | paths
from typing import Dict, List, Optional, Tuple  # أنواع البيانات | type hints

import pandas as pd  # جداول النتائج | results tables

from .assistant import CallCounter, build_qa_chain, is_refusal, sources_from_docs  # أدوات المساعد | assistant tools
from .config import Config  # الإعدادات | config
from .ingest import INGEST_VERSION, tokenize_words  # تقسيم الكلمات وبصمة التنضيف | words and cleaning version
from .models import build_llm  # بناء الموديل | build the model
from .quota import can_afford, estimate_calls, get_guard, judge_calls_for, note_quota_error, retrieval_calls  # الحصة اليومية | the daily quota
from .retrieval import IndexManager, build_retriever, get_chunks  # الفهرس والـ retriever | index and retriever

log = logging.getLogger(__name__)  # مسجّل هذا الملف | this file's logger


def import_eval_chains():  # استيراد كلاسات التقييم | import the evaluation classes
    try:  # الأول من langchain_classic | first from langchain_classic
        from langchain_classic.evaluation.qa import QAEvalChain, QAGenerateChain  # LangChain 1.x | LangChain 1.x
    except ImportError:  # لو المسار مختلف | if the path differs
        from langchain.evaluation.qa import QAEvalChain, QAGenerateChain  # المسار القديم | the old path
    return QAEvalChain, QAGenerateChain  # رجّع الكلاسين | return both classes


def overlap_ratio(query: str, passage: str) -> float:  # نسبة كلمات السؤال الموجودة في المقطع | share of question words in the passage
    q = set(tokenize_words(query))  # كلمات السؤال | question words
    if not q:  # سؤال فاضي | empty question
        return 0.0  # صفر | zero
    return len(q & set(tokenize_words(passage))) / len(q)  # النسبة | the ratio


def flatten_qa_pair(item: Dict) -> Optional[Dict]:  # فرد ناتج apply_and_parse (متداخل في 1.x) | flatten apply_and_parse output (nested on 1.x)
    pair = item.get("qa_pairs", item)  # في 1.x جوه qa_pairs | in 1.x it is nested in qa_pairs
    if not isinstance(pair, dict) or not pair.get("query") or not pair.get("answer"):  # ناقص | incomplete
        return None  # تجاهله | ignore it
    return {"query": str(pair["query"]).strip(), "answer": str(pair["answer"]).strip()}  # زوج سؤال وإجابة | a query-answer pair


def make_item(idx: int, qtype: str, query: str, answer: str, file: str = "", page: Optional[int] = None, origin: str = "generated", alt_pages: Optional[List[int]] = None) -> Dict:  # عنصر اختبار | a test item
    item = {"id": idx, "type": qtype, "query": query, "answer": answer, "expected_file": file, "expected_page": page, "origin": origin}  # query وanswer هما اللي المصحّح بيتوقعهم | query and answer are what the grader expects
    if alt_pages:  # صفحات تانية مقبولة لنفس الإجابة | other pages that also hold the answer
        item["alt_pages"] = [int(p) for p in alt_pages]  # احفظها كأرقام | store them as integers
    return item  # رجّع العنصر | return the item


def save_golden(items: List[Dict], path) -> None:  # احفظ JSONL | save as JSONL
    Path(path).write_text("\n".join(json.dumps(i, ensure_ascii=False) for i in items), encoding="utf-8")  # سطر لكل عنصر | one line per item


def load_golden(path) -> List[Dict]:  # اقرأ JSONL | load JSONL
    lines = Path(path).read_text(encoding="utf-8").splitlines()  # الأسطر | the lines
    return [json.loads(line) for line in lines if line.strip()]  # حوّلها لقواميس | parse them


def parse_grade(g: Dict) -> bool:  # اقرأ تقدير QAEvalChain | read a QAEvalChain grade
    text = str(g.get("results", g.get("text", ""))).upper()  # المفتاح results أو text | key results or text
    if "INCORRECT" in text:  # افحص INCORRECT قبل CORRECT | check INCORRECT first
        return False  # غلط | wrong
    return "CORRECT" in text  # صح لو فيها CORRECT | right if it has CORRECT


def page_hit(item: Dict, found) -> bool:  # هل الصفحة الصح بين المسترجَع؟ | is a right page among the retrieved ones?
    pages = [item.get("expected_page")] + list(item.get("alt_pages") or [])  # الصفحة المتوقعة وبدايلها | the expected page and its alternatives
    return any((item.get("expected_file"), p) in found for p in pages if p is not None)  # أي واحدة منهم كفاية | any one is enough


def norm_text(text: str) -> str:  # نص موحّد للبحث | text normalized for searching
    return " ".join(tokenize_words(text))  # كلمات صغيرة بمسافة واحدة | lowercase words with single spaces


def locate_pages(pages: List, file: str, keywords: List[str]) -> List[int]:  # دوّر على الصفحة اللي فيها كل الكلمات | find the pages that contain all keywords
    wanted = [norm_text(k) for k in keywords if norm_text(k)]  # الكلمات الموحّدة | normalized keywords
    if not wanted:  # مفيش كلمات بحث | no keywords
        return []  # مفيش نتيجة | no result
    found = []  # الصفحات اللي لقيناها | pages found
    for d in pages:  # لكل صفحة | for each page
        if d.metadata.get("source") != file:  # ملف تاني | another file
            continue  # تخطّاه | skip it
        text = norm_text(d.page_content)  # نص الصفحة الموحّد | the normalized page text
        if all(k in text for k in wanted):  # كل الكلمات موجودة | every keyword is present
            found.append(int(d.metadata.get("page", 0)))  # سجّل رقم الصفحة | record the page number
    return sorted(set(found))  # الصفحات بترتيب من غير تكرار | sorted pages without repeats


def build_hand_items(pages: List, answerable: List[Dict], unanswerable: List) -> Tuple[List[Dict], List[str], List[str]]:  # حوّل الأسئلة اليدوية لعناصر واتأكد منها من غير API | turn hand-written questions into items and verify them with no API
    if len(answerable) > 49 or len(unanswerable) > 49:  # الأرقام محجوزة | ids are reserved
        raise ValueError("at most 49 hand-written answerable and 49 unanswerable questions")  # خطأ واضح | clear error
    items, problems, warnings = [], [], []  # العناصر والمشاكل والتحذيرات | items, problems, warnings
    for n, h in enumerate(answerable, start=1):  # الأسئلة اللي ليها إجابة | answerable questions
        if h.get("page") is not None:  # صفحة مكتوبة يدوياً | a page given by hand
            found = [int(h["page"])]  # استخدمها | use it
        else:  # صفحة بتتحدد من الكلمات | the page is found from keywords
            found = locate_pages(pages, h["file"], h.get("find", []))  # دوّر | search
        if not found:  # ما لقيناش الصفحة | the page was not found
            problems.append(f"answerable #{n} skipped: no page of {h['file']} contains {h.get('find')} | {h['query'][:60]}")  # سجّل المشكلة | record the problem
            continue  # تخطّى السؤال ده | skip this question
        if len(found) > 1:  # الكلمات في أكتر من صفحة | the keywords occur on several pages
            warnings.append(f"answerable #{n}: the keywords occur on pages {found}, any of them counts as a hit")  # تحذير | warning
        items.append(make_item(n, "answerable", h["query"], h["answer"], h["file"], found[0], origin="hand", alt_pages=found[1:]))  # العنصر | the item
    for n, u in enumerate(unanswerable, start=1):  # الأسئلة اللي مالهاش إجابة | unanswerable questions
        entry = {"query": u} if isinstance(u, str) else dict(u)  # وحّد الشكل | unify the shape
        for d in pages:  # دوّر في كل الملفات | search every file
            for kw in entry.get("absent", []):  # لكل كلمة | for each keyword
                if norm_text(kw) and norm_text(kw) in norm_text(d.page_content):  # الكلمة موجودة | the keyword is present
                    warnings.append(f"unanswerable #{n}: '{kw}' appears in {d.metadata.get('source')} p.{d.metadata.get('page')}, check the answer is really absent")  # تحذير | warning
        items.append(make_item(50 + n, "unanswerable", entry["query"], "I don't know", origin="hand"))  # العنصر | the item
    return items, problems, sorted(set(warnings))  # الناتج | the output


def wilson_interval(successes: int, n: int, z: float = 1.96) -> Tuple[float, float]:  # فترة ثقة 95% لنسبة | 95% confidence interval for a rate
    if n <= 0:  # مفيش عينة | no sample
        return 0.0, 1.0  # مفيش معلومة | no information
    p = successes / n  # النسبة | the rate
    denom = 1 + z * z / n  # المقام | the denominator
    centre = (p + z * z / (2 * n)) / denom  # المركز | the centre
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom  # نص العرض | the half width
    return max(0.0, centre - half), min(1.0, centre + half)  # الحدود | the bounds


def format_ci(successes: int, n: int) -> str:  # فترة الثقة كنص | the interval as text
    lo, hi = wilson_interval(successes, n)  # الحدود | the bounds
    return f"{lo:.2f}-{hi:.2f}"  # نص مختصر | a short text


def format_rate(successes: int, n: int) -> str:  # نسبة مع n وفترة الثقة | a rate with n and its interval
    if n <= 0:  # مفيش عينة | no sample
        return "n/a (n=0)"  # مفيش رقم | no number
    return f"{successes / n:.3f} ({successes}/{n}, 95% CI {format_ci(successes, n)})"  # الرقم ومعاه n | the number with its n


def readme_metrics(df: pd.DataFrame, judge_model: str = "") -> Dict[str, str]:  # مقاييس الـ README ومعاها n | README metrics, each with its n
    out: Dict[str, str] = {}  # الناتج | the output
    if df.empty:  # مفيش نتايج | no results
        return out  # فاضي | empty
    total = len(df)  # كل الصفوف | all rows
    df = df[df["error"] == ""]  # الصفوف السليمة بس | rows without errors only
    ans = df[df["type"] == "answerable"]  # أسئلة ليها إجابة | answerable rows
    un = df[df["type"] == "unanswerable"]  # أسئلة مالهاش إجابة | unanswerable rows
    if len(ans):  # لو فيه أسئلة ليها إجابة | if there are any
        out["retrieval_hit"] = format_rate(int((ans["retrieval_hit"] == True).sum()), len(ans))  # الصفحة الصح | the right page
        judged = ans["judge_correct"].dropna()  # المصحَّح فعلاً | actually graded
        out["judge_correct"] = format_rate(int((judged == True).sum()), len(judged)) + (f" graded by {judge_model}" if judge_model else "")  # الصح | correct
        out["false_refusal"] = format_rate(int(ans["refused"].astype(bool).sum()), len(ans))  # الرفض الغلط | false refusals
    if len(un):  # لو فيه أسئلة مالهاش إجابة | if there are any
        out["refusal_acc"] = format_rate(int(un["refused"].astype(bool).sum()), len(un))  # الرفض الصح | correct refusals
    out["questions"] = f"{len(df)} ({len(ans)} answerable, {len(un)} unanswerable), {total - len(df)} failed with an error"  # حجم العينة والأخطاء | the sample size and errors
    return out  # رجّع الجدول | return the table


JUDGE_PROMPT = """You are a strict teacher grading student answers against reference answers.
For every numbered item decide whether the STUDENT ANSWER is CORRECT or INCORRECT compared with the REFERENCE ANSWER.
An answer is CORRECT when it states the key facts of the reference and does not contradict it; extra correct detail is fine.
Reply with ONLY a JSON list, one object per item, exactly like: [{"id": 1, "verdict": "CORRECT"}, {"id": 2, "verdict": "INCORRECT"}]
Do not add any other text.

__ITEMS__
"""  # برومبت التصحيح بالدفعات | the batch grading prompt


def message_text(resp) -> str:  # نص رد الموديل | the text of a model reply
    content = getattr(resp, "content", resp)  # المحتوى | the content
    if isinstance(content, list):  # محتوى على أجزاء | content in parts
        return "".join(part.get("text", "") if isinstance(part, dict) else str(part) for part in content)  # اجمع النصوص | join the texts
    return str(content)  # النص | the text


def parse_batch_grades(text: str, ids: List[int]) -> Dict[int, bool]:  # اقرأ تقديرات الدفعة | read the grades of one batch
    clean = re.sub(r"```(?:json)?", "", text).strip()  # شيل أسوار الكود | strip code fences
    found: Dict[int, bool] = {}  # id إلى صح/غلط | id to right/wrong
    try:  # جرّب JSON | try JSON
        data = json.loads(clean)  # حلّل النص | parse the text
        for obj in data if isinstance(data, list) else []:  # لكل عنصر | for each element
            verdict = str(obj.get("verdict", "")).upper().strip()  # التقدير | the verdict
            if verdict in {"CORRECT", "INCORRECT"}:  # تقدير سليم | a valid verdict
                found[int(obj["id"])] = verdict == "CORRECT"  # سجّله | record it
    except (ValueError, TypeError, AttributeError, KeyError):  # JSON تالف | broken JSON
        for m in re.finditer(r'"id"\s*:\s*(\d+)\s*,\s*"verdict"\s*:\s*"(CORRECT|INCORRECT)"', clean, flags=re.IGNORECASE):  # بديل بالتعابير | a regex fallback
            found[int(m.group(1))] = m.group(2).upper() == "CORRECT"  # سجّله | record it
    return {i: found[i] for i in ids if i in found}  # المطلوبين بس | only the requested ids


def needs_judge(row: Dict, judge_name: str) -> bool:  # هل الصف محتاج تصحيح؟ | does the row need grading?
    if row.get("type") != "answerable" or row.get("refused") or row.get("error"):  # مش محتاج | not needed
        return False  # لا | no
    return row.get("judge_correct") is None or row.get("judge_model") != judge_name  # لسه أو اتصحح بموديل تاني | not graded yet or graded by another model


def judge_pending(pending: List[Dict], judge_llm, cfg: Config, checkpoint, key: str, judge_name: str, delay_s: float = 1.0) -> bool:  # صحّح الإجابات المعلّقة بدفعات | grade pending answers in batches
    guard = get_guard(cfg, judge_name)  # حارس موديل التصحيح | the grader's guard
    size = max(1, cfg.judge_batch_size)  # حجم الدفعة | the batch size
    for start in range(0, len(pending), size):  # لكل دفعة | for each batch
        batch = pending[start:start + size]  # إجابات الدفعة | this batch's answers
        if guard.remaining() < 1:  # ميزانية التصحيح خلصت | the grading budget is gone
            return True  # وقّف | stop
        blocks = [f"ITEM {r['id']}\nQUESTION: {r['query']}\nREFERENCE ANSWER: {r['reference']}\nSTUDENT ANSWER: {str(r['result'])[:1500]}" for r in batch]  # نص كل عنصر | each item's text
        prompt = JUDGE_PROMPT.replace("__ITEMS__", "\n\n".join(blocks))  # البرومبت الكامل | the full prompt
        try:  # جرّب نداء واحد للدفعة | try one call for the batch
            reply = message_text(judge_llm.invoke(prompt))  # رد المصحّح | the grader's reply
        except Exception as e:  # أي خطأ | any error
            if note_quota_error(e, cfg, judge_name):  # خطأ حصة لموديل التصحيح | a quota error of the grader
                return True  # وقّف | stop
            log.warning("grading batch failed: %r", e)  # سجّل | log it
            continue  # كمّل بالدفعة اللي بعدها | carry on with the next batch
        verdicts = parse_batch_grades(reply, [r["id"] for r in batch])  # التقديرات | the verdicts
        for r in batch:  # لكل صف | for each row
            if r["id"] in verdicts:  # لو اتقرا تقديره | if its verdict was read
                r["judge_correct"] = verdicts[r["id"]]  # سجّل التقدير | record it
                r["judge_model"] = judge_name  # وسجّل مين صحّح | and who graded it
                append_checkpoint(checkpoint, key, r)  # احفظ الصف المحدّث | save the updated row
        time.sleep(delay_s)  # استراحة | pause
    return False  # خلصنا من غير توقف | finished without stopping


def generate_examples(vs, llm, n: int, cfg: Config, seed: int = 42, min_chars: int = 300, max_overlap: float = 0.7, exclude=None, start_id: int = 1, delay_s: float = 1.0, model: Optional[str] = None) -> Tuple[List[Dict], bool]:  # ولّد أسئلة ووقّف عند الحصة | generate questions and stop at the budget
    _, QAGenerateChain = import_eval_chains()  # كلاس التوليد | the generator class
    skip = set(exclude or [])  # صفحات مستخدمة قبل كده | pages already used
    pool = [c for c in get_chunks(vs) if len(c.page_content) >= min_chars]  # مقاطع طويلة كفاية | chunks long enough
    random.Random(seed).shuffle(pool)  # ترتيب عشوائي ثابت | fixed random order
    gen = QAGenerateChain.from_llm(llm)  # سلسلة التوليد | the generation chain
    guard = get_guard(cfg, model or cfg.llm_model)  # حارس موديل التوليد | the generating model's guard
    items: List[Dict] = []  # الناتج | the output
    stopped = False  # هل وقفنا بسبب الحصة؟ | did we stop because of the budget?
    for chunk in pool:  # لكل مقطع | for each chunk
        if len(items) >= n:  # كفاية | enough
            break  # وقّف | stop
        page_key = (chunk.metadata.get("source"), chunk.metadata.get("page"))  # الملف والصفحة | file and page
        if page_key in skip:  # صفحة اتغطّت | a page already covered
            continue  # تخطّاها | skip it
        if guard.remaining() < 1:  # الميزانية خلصت | the budget is gone
            stopped = True  # سجّل | record it
            break  # وقّف | stop
        try:  # جرّب التوليد | try generating
            raw = gen.apply_and_parse([{"doc": chunk.page_content}])  # نداء واحد لكل مقطع | one call per chunk
        except Exception as e:  # أي خطأ | any error
            if note_quota_error(e, cfg, model):  # خطأ حصة | a quota error
                stopped = True  # سجّل | record it
                break  # وقّف | stop
            log.warning("generation failed: %r", e)  # سجّل | log it
            continue  # كمّل | carry on
        pair = flatten_qa_pair(raw[0]) if raw else None  # فرد الناتج | flatten the output
        if not pair or overlap_ratio(pair["query"], chunk.page_content) > max_overlap:  # ناقص أو ناسخ للمقطع | incomplete or copies the passage
            continue  # تجاهله | ignore it
        skip.add(page_key)  # سؤال واحد لكل صفحة | one question per page
        items.append(make_item(start_id + len(items), "answerable", pair["query"], pair["answer"], page_key[0] or "", page_key[1]))  # أضفه | add it
        time.sleep(delay_s)  # استراحة | pause
    return items, stopped  # الأسئلة وهل وقفنا | the questions and whether we stopped


def cfg_key(cfg: Config) -> str:  # مفتاح الإعدادات اللي بتأثر على النتايج | key of the settings that affect results
    parts = [cfg.retrieval_mode, cfg.k, cfg.fetch_k, cfg.lambda_mult, cfg.chain_type, cfg.splitter, cfg.chunk_size, cfg.chunk_overlap, cfg.llm_model, cfg.answer_language]  # الإعدادات | the settings
    parts.append(INGEST_VERSION)  # تغيير التنضيف يلغي النتايج القديمة | new cleaning invalidates old results
    return hashlib.sha256("|".join(str(p) for p in parts).encode()).hexdigest()[:12]  # بصمة قصيرة | a short fingerprint


def load_checkpoint(path, key: str) -> Dict[int, Dict]:  # اقرأ النتايج المحفوظة لنفس الإعدادات | read saved rows for the same settings
    done: Dict[int, Dict] = {}  # id ← صف | id to row
    if path and Path(path).exists():  # لو فيه ملف | if the file exists
        for line in Path(path).read_text(encoding="utf-8").splitlines():  # لكل سطر | for each line
            try:  # جرّب القراءة | try parsing
                rec = json.loads(line)  # السجل | the record
            except json.JSONDecodeError:  # سطر تالف | a corrupt line
                continue  # تجاهله | ignore it
            if rec.get("key") == key:  # نفس الإعدادات | the same settings
                done[rec["row"]["id"]] = rec["row"]  # احتفظ بالصف | keep the row
    return done  # المحفوظ | the saved rows


def append_checkpoint(path, key: str, row: Dict) -> None:  # أضف صف للملف | append a row to the file
    if path:  # لو فيه ملف | if there is a file
        Path(path).parent.mkdir(parents=True, exist_ok=True)  # أنشئ المجلد | create the folder
        with open(path, "a", encoding="utf-8") as f:  # افتح للإضافة | open for appending
            f.write(json.dumps({"key": key, "row": row}, ensure_ascii=False) + "\n")  # سطر JSON | a JSON line


def run_eval(qa, golden: List[Dict], cfg: Config, judge_llm=None, counter: Optional[CallCounter] = None, delay_s: float = 1.0, checkpoint=None) -> Tuple[pd.DataFrame, bool]:  # شغّل التقييم وكمّل من حيث وقفت | run the evaluation and resume where it stopped
    key = cfg_key(cfg)  # مفتاح الإعدادات | the settings key
    done = load_checkpoint(checkpoint, key)  # اللي اتعمل قبل كده | what is already done
    done = {i: r for i, r in done.items() if not r.get("error")}  # الفاشل مش محسوب لحد ما يتعاد | failed rows do not count until rerun
    judge_name = cfg.judge_model or cfg.llm_model  # اسم موديل التصحيح | the grader's name
    same_model = get_guard(cfg, judge_name) is get_guard(cfg, cfg.llm_model)  # التصحيح من نفس ميزانية الإجابة؟ | does grading share the answer budget?
    n_answerable = sum(1 for g in golden if g["type"] == "answerable")  # أسئلة ليها إجابة | answerable questions
    judge_reserve = judge_calls_for(cfg, n_answerable) if (judge_llm is not None and same_model) else 0  # احجز نداءات التصحيح لو الميزانية واحدة | reserve grading calls when the budget is shared
    stopped = False  # هل وقفنا بسبب الحصة؟ | did we stop because of the budget?
    for item in golden:  # لكل سؤال | for each question
        old = done.get(item["id"])  # نتيجة محفوظة | a saved result
        if old is not None and old.get("query") == item["query"] and not old.get("error"):  # اتعمل ونفس السؤال | done and the same question
            continue  # تخطّاه | skip it
        answerable = item["type"] == "answerable"  # هل ليه إجابة؟ | is it answerable?
        if not can_afford(cfg, estimate_calls(cfg), judge_reserve):  # ميزانية الإجابة مش كفاية | the answer budget is short
            stopped = True  # سجّل | record it
            break  # وقّف بنضافة | stop cleanly
        row = {"id": item["id"], "type": item["type"], "query": item["query"], "reference": item["answer"], "result": "", "refused": False, "retrieval_hit": None, "judge_correct": None, "judge_model": "", "calls": None, "error": ""}  # صف فاضي | an empty row
        before = counter.calls if counter else 0  # عدّاد قبل السؤال | counter before the question
        try:  # جرّب | try
            out = qa.invoke({"query": item["query"]}, config={"callbacks": [counter]} if counter else {})  # شغّل الـ chain | run the chain
            row["result"] = str(out["result"]).strip()  # الإجابة | the answer
            row["refused"] = is_refusal(row["result"])  # هل رفض؟ | did it refuse?
            if answerable:  # لو ليه إجابة | if answerable
                shown = {(s["file"], s["page"]) for s in sources_from_docs(out.get("source_documents", []))}  # الملف والصفحة المعروضين | file and page shown
                row["retrieval_hit"] = page_hit(item, shown)  # هل الصفحة الصح بينهم؟ | is a right page among them?
                if row["refused"]:  # الرفض = إجابة غلط | a refusal counts as wrong
                    row["judge_correct"] = False  # غلط من غير نداء تصحيح | wrong with no grading call
        except Exception as e:  # أي خطأ | any error
            if note_quota_error(e, cfg):  # خطأ حصة | a quota error
                stopped = True  # سجّل | record it
                break  # وقّف من غير ما نحفظ السؤال ده | stop without saving this question
            row["error"] = repr(e)  # سجّل السبب | record the cause
        row["calls"] = (counter.calls - before) if counter else None  # نداءات السؤال | calls for this question
        done[item["id"]] = row  # احفظ في الذاكرة | keep in memory
        append_checkpoint(checkpoint, key, row)  # احفظ في الملف | save to the file
        time.sleep(delay_s)  # استراحة لحدود الـ API | pause for API limits
    if judge_llm is not None:  # لو فيه موديل تصحيح | if there is a grader model
        pending = [done[g["id"]] for g in golden if g["id"] in done and needs_judge(done[g["id"]], judge_name)]  # الإجابات المنتظرة تصحيح | answers waiting to be graded
        if pending and (not stopped or len(pending) >= cfg.judge_batch_size):  # اصبر لحد ما الدفعة تتملي لو لسه وقفنا | wait for a full batch when we have just stopped
            stopped = judge_pending(pending, judge_llm, cfg, checkpoint, key, judge_name, delay_s) or stopped  # صحّح بدفعات | grade in batches
    rows = [done[g["id"]] for g in golden if g["id"] in done]  # الصفوف بترتيب الأسئلة | rows in question order
    return pd.DataFrame(rows), stopped  # الجدول وهل وقفنا | the table and whether we stopped


def summarize_eval(df: pd.DataFrame) -> Dict:  # لخّص المقاييس | summarize the metrics
    m: Dict = {}  # الناتج | the output
    if df.empty:  # لسه مفيش نتايج | no results yet
        return {"n": 0}  # عدد صفر | zero rows
    ans = df[df["type"] == "answerable"]  # أسئلة ليها إجابة | answerable rows
    un = df[df["type"] == "unanswerable"]  # أسئلة مالهاش إجابة | unanswerable rows
    if len(ans):  # لو فيه أسئلة ليها إجابة | if there are any
        m["retrieval_hit"] = round(float(ans["retrieval_hit"].astype(float).mean()), 3)  # نسبة الاسترجاع الصح | retrieval hit rate
        judged = ans["judge_correct"].dropna().astype(float)  # التقديرات الموجودة | grades available
        m["judge_correct"] = round(float(judged.mean()), 3) if len(judged) else None  # نسبة الصح | correct rate
        m["false_refusal"] = round(float(ans["refused"].astype(float).mean()), 3)  # نسبة الرفض الغلط | false refusal rate
        m["n_judged"] = int(len(judged))  # كام إجابة اتصحّحت فعلاً | how many answers were really graded
    if len(un):  # لو فيه أسئلة مالهاش إجابة | if there are any
        m["refusal_acc"] = round(float(un["refused"].astype(float).mean()), 3)  # نسبة الرفض الصح | correct refusal rate
    if "calls" in df.columns and df["calls"].notna().any():  # لو العدّاد اتستخدم | if the counter was used
        m["calls_per_q"] = round(float(df["calls"].astype(float).mean()), 2)  # متوسط النداءات | average calls
    m["n_answerable"] = int(len(ans))  # عدد الأسئلة اللي ليها إجابة | number of answerable questions
    m["n_unanswerable"] = int(len(un))  # عدد الأسئلة اللي مالهاش إجابة | number of unanswerable questions
    m["errors"] = int((df["error"] != "").sum())  # أسئلة فشلت بخطأ | questions that failed
    m["n"] = len(df)  # العدد الكلي | total count
    return m  # رجّع المقاييس | return the metrics


def retrieval_only_eval(vs, cfg: Config, golden: List[Dict], llm=None, n_eval: Optional[int] = None) -> Tuple[pd.DataFrame, bool]:  # تقييم الاسترجاع بس (من غير توليد) | retrieval-only evaluation (no generation)
    items = [g for g in golden if g["type"] == "answerable"]  # الأسئلة اللي ليها صفحة متوقعة | questions with an expected page
    if n_eval:  # لو حددنا عدد | if a number was given
        items = items[:n_eval]  # أول n | the first n
    guard = get_guard(cfg, cfg.llm_model)  # حارس الحصة | the quota guard
    retriever = build_retriever(vs, cfg, llm=llm)  # الـ retriever | the retriever
    rows: List[Dict] = []  # الصفوف | the rows
    stopped = False  # هل وقفنا بسبب الحصة؟ | did we stop because of the budget?
    for item in items:  # لكل سؤال | for each question
        if retrieval_calls(cfg) and guard.remaining() < retrieval_calls(cfg):  # الطرق اللي بتستخدم LLM | modes that use an LLM
            stopped = True  # سجّل | record it
            break  # وقّف | stop
        try:  # جرّب الاسترجاع | try retrieving
            docs = retriever.invoke(item["query"])  # المقاطع | the chunks
        except Exception as e:  # أي خطأ | any error
            if note_quota_error(e, cfg):  # خطأ حصة | a quota error
                stopped = True  # سجّل | record it
                break  # وقّف | stop
            rows.append({"id": item["id"], "query": item["query"], "retrieval_hit": False, "diversity": 0.0, "n_docs": 0, "error": repr(e)})  # سجّل الخطأ | record the error
            continue  # كمّل | carry on
        found = [(d.metadata.get("source"), d.metadata.get("page")) for d in docs]  # الملف والصفحة | file and page
        unique = len(set(found))  # مقاطع مختلفة | distinct chunks
        rows.append({"id": item["id"], "query": item["query"], "retrieval_hit": page_hit(item, found), "diversity": unique / max(len(docs), 1), "n_docs": len(docs), "error": ""})  # صف النتيجة | the result row
    return pd.DataFrame(rows), stopped  # الجدول وهل وقفنا | the table and whether we stopped


def summarize_retrieval(df: pd.DataFrame) -> Dict:  # لخّص مقاييس الاسترجاع | summarize retrieval metrics
    if df.empty:  # لسه مفيش نتايج | no results yet
        return {"n": 0}  # عدد صفر | zero rows
    ok = df[df["error"] == ""]  # الأخطاء مش بتتحسب إجابات غلط | errors are not counted as misses
    return {  # المقاييس | the metrics
        "retrieval_hit": round(float(ok["retrieval_hit"].astype(float).mean()), 3) if len(ok) else None,  # نسبة الصفحة الصح | right-page rate
        "diversity": round(float(ok["diversity"].mean()), 3) if len(ok) else None,  # التنوع | diversity
        "errors": int((df["error"] != "").sum()),  # الأخطاء | errors
        "n": len(df),  # العدد | count
    }  # نهاية المقاييس | end of the metrics


def run_ablation(variants: Dict[str, Config], golden: List[Dict], embeddings, mode: str = "retrieval", judge_llm=None, n_eval: Optional[int] = None) -> pd.DataFrame:  # قارن إعدادات | compare settings
    out = []  # صفوف المقارنة | comparison rows
    for name, cfg in variants.items():  # لكل تجربة | for each experiment
        try:  # تجربة تقع متوقعش الباقي | one failure must not lose the rest
            vs, _ = IndexManager(cfg, embeddings).build(cfg.data_dir)  # كل إعدادات ليها فهرس | each settings has its own index
            llm = build_llm(cfg)  # موديل الإجابة | the answer model
            if mode == "retrieval":  # استرجاع بس | retrieval only
                df, stopped = retrieval_only_eval(vs, cfg, golden, llm=llm, n_eval=n_eval)  # من غير توليد | no generation
                summary = summarize_retrieval(df)  # المقاييس | the metrics
                ok = df[df["error"] == ""] if len(df) else df  # الصفوف السليمة | the rows without errors
                summary["retrieval_hit_ci95"] = format_ci(int((ok["retrieval_hit"] == True).sum()), len(ok)) if len(ok) else "n/a"  # فترة الثقة | the confidence interval
            else:  # تقييم كامل | the full evaluation
                qa = build_qa_chain(llm, build_retriever(vs, cfg, llm=llm), cfg)  # chain التجربة | the experiment's chain
                subset = golden if n_eval is None else golden[:n_eval]  # نفس الأسئلة لكل التجارب | the same questions for every experiment
                ckpt = Path(cfg.output_dir) / f"checkpoint_{name}.jsonl"  # ملف تقدّم التجربة | the experiment's progress file
                df, stopped = run_eval(qa, subset, cfg, judge_llm=judge_llm, counter=CallCounter(), delay_s=cfg.eval_delay_s, checkpoint=ckpt)  # كمّل من حيث وقفت | resume where it stopped
                summary = summarize_eval(df)  # المقاييس | the metrics
            out.append({"experiment": name, **summary, "complete": not stopped})
        except Exception as e:  # سجّل وكمّل | record and continue
            log.warning("experiment %s failed: %r", name, e)
            out.append({"experiment": name, "complete": False, "failure": repr(e)[:200]})
    return pd.DataFrame(out)  # رجّع الجدول | return the table
