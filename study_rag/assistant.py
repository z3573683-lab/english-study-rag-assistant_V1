import time  # قياس الوقت | timing
import logging  # تسجيل الأخطاء | logging
from typing import Dict, List, Optional  # أنواع البيانات | type hints

from langchain_core.callbacks import BaseCallbackHandler  # أساس العدّاد | base class of the counter
from langchain_core.prompts import PromptTemplate  # قالب البرومبت | prompt template

from .config import Config  # الإعدادات | config
from .quota import estimate_calls, get_guard, note_quota_error  # الحصة اليومية | the daily quota
from .retrieval import build_retriever, resolve_file  # الـ retriever ومطابقة الملف | retriever and file matching

log = logging.getLogger(__name__)  # مسجّل هذا الملف | this file's logger

NOT_FOUND_TEXT = {  # رسالة الرفض حسب اللغة | refusal message per language
    "English": "I couldn't find the answer to this in your documents.",  # بالإنجليزي | English
    "Arabic": "مش لاقي إجابة السؤال ده في الملفات اللي رفعتها.",  # بالعربي | Arabic
}  # نهاية القاموس | end of the dictionary
ERROR_TEXT = {  # رسالة الخطأ حسب اللغة | error message per language
    "English": "Something went wrong while contacting the model. Please try again.",  # بالإنجليزي | English
    "Arabic": "حصلت مشكلة في الاتصال بالموديل. جرّب تاني.",  # بالعربي | Arabic
}  # نهاية القاموس | end of the dictionary
QUOTA_TEXT = {  # رسالة انتهاء الحصة | quota-used-up message
    "English": "Today's model request budget is used up. It resets at midnight Pacific time; please try again later.",  # بالإنجليزي | English
    "Arabic": "ميزانية طلبات الموديل خلصت النهارده وبتتجدد منتصف الليل بتوقيت المحيط الهادي. جرّب بعدين.",  # بالعربي | Arabic
}  # نهاية القاموس | end of the dictionary

QA_TEMPLATE = """Use the following pieces of context to answer the question at the end. If you don't know the answer, or the context does not contain it, reply with exactly the English words: I don't know. Don't try to make up an answer. Use three sentences maximum. Keep the answer as concise as possible. Write the answer in __LANGUAGE__.
{context}
Question: {question}
Helpful Answer:"""  # قالب البرومبت | the prompt template


def make_qa_prompt(cfg: Config) -> PromptTemplate:  # ابنِ البرومبت المخصص | build the custom prompt
    return PromptTemplate.from_template(QA_TEMPLATE.replace("__LANGUAGE__", cfg.answer_language))  # لازم فيه context وquestion | must hold context and question


def is_refusal(text: str) -> bool:  # هل الموديل قال مش عارف؟ | did the model say it doesn't know?
    t = text.strip().lower().replace("\u2019", "'")  # وحّد علامة الاقتباس | normalize the apostrophe
    return t.startswith("i don't know") or t.startswith("i do not know")  # عبارة الرفض | the refusal phrase


def sources_from_docs(docs: List) -> List[Dict]:  # المصادر من المقاطع المسترجعة | sources from retrieved chunks
    seen, out = set(), []  # اللي شفناه والناتج | seen set and output
    for d in docs:  # لكل مقطع | for each chunk
        key = (d.metadata.get("source"), d.metadata.get("page"))  # الملف والصفحة | file and page
        if key in seen:  # لو متكرر | if repeated
            continue  # تخطّاه | skip it
        seen.add(key)  # سجّله | remember it
        out.append({"file": key[0], "page": key[1]})  # أضفه | add it
    return out  # رجّع المصادر | return the sources


class CallCounter(BaseCallbackHandler):  # عدّاد نداءات الـ LLM | LLM call counter
    def __init__(self):  # التهيئة | initializer
        self.reset()  # ابدأ من صفر | start from zero

    def reset(self) -> None:  # صفّر العدّاد | reset the counter
        self.calls = 0  # عدد النداءات | number of calls
        self.started = time.time()  # وقت البداية | start time

    def on_chat_model_start(self, serialized, messages, **kwargs):  # بيتنادى مع كل نداء chat | called on every chat call
        self.calls += 1  # زوّد العدّاد | increment

    def on_llm_start(self, serialized, prompts, **kwargs):  # بيتنادى مع الموديلات النصية | called for text models
        self.calls += 1  # زوّد العدّاد | increment

    def summary(self) -> Dict:  # ملخص العدّاد | counter summary
        return {"calls": self.calls, "seconds": round(time.time() - self.started, 2)}  # النداءات والوقت | calls and time


def build_memory(cfg: Config, llm):  # اختر الذاكرة من الإعدادات | choose the memory from the config
    from langchain_classic.memory import (  #
        ConversationBufferMemory,  # كل حاجة | everything
        ConversationBufferWindowMemory,  # آخر k | last k
        ConversationSummaryBufferMemory,  # ملخص + آخر رسايل | summary + recent
        ConversationTokenBufferMemory,  # حد توكنز | token limit
    )  # نهاية الاستيراد | end of imports
    common = {"memory_key": "chat_history", "return_messages": True, "output_key": "answer"}  # إعدادات الذاكرة | memory settings
    if cfg.memory_type == "buffer":  # الذاكرة الكاملة | full buffer
        return ConversationBufferMemory(**common)  # أبسط نوع | the simplest
    if cfg.memory_type == "window":  # نافذة | window
        return ConversationBufferWindowMemory(k=cfg.memory_k, **common)  # آخر k أدوار | last k turns
    if cfg.memory_type == "token_buffer":  # حد توكنز | token limit
        return ConversationTokenBufferMemory(llm=llm, max_token_limit=cfg.memory_max_tokens, **common)  # بيحتاج الـ llm يعدّ | needs the llm to count
    return ConversationSummaryBufferMemory(llm=llm, max_token_limit=cfg.memory_max_tokens, **common)  # ملخص للقديم | summary of the old part


def build_qa_chain(llm, retriever, cfg: Config):  # سلسلة السؤال والجواب | QA chain
    from langchain_classic.chains import RetrievalQA  #
    kwargs = {"prompt": make_qa_prompt(cfg)} if cfg.chain_type == "stuff" else {}  # البرومبت المخصص مع stuff بس | custom prompt with stuff only
    return RetrievalQA.from_chain_type(  # أنشئ الـ chain | create the chain
        llm,  # موديل الإجابة | the answer model
        chain_type=cfg.chain_type,  # stuff أو map_reduce أو refine | the chain type
        retriever=retriever,  # الـ retriever | the retriever
        return_source_documents=True,  # رجّع المصادر | return the sources
        chain_type_kwargs=kwargs,  # البرومبت | the prompt
    )  # نهاية الإنشاء | end of creation


def build_chat_chain(llm, retriever, memory, cfg: Config):  # سلسلة المحادثة | chat chain
    from langchain_classic.chains import ConversationalRetrievalChain  #
    return ConversationalRetrievalChain.from_llm(  # أنشئ الـ chain | create the chain
        llm=llm,  # موديل الإجابة | the answer model
        retriever=retriever,  # الـ retriever | the retriever
        memory=memory,  # الذاكرة | the memory
        return_source_documents=True,  # رجّع المصادر | return the sources
        return_generated_question=True,  # رجّع السؤال المستقل | return the standalone question
        combine_docs_chain_kwargs={"prompt": make_qa_prompt(cfg)},  # البرومبت المخصص | the custom prompt
    )  # نهاية الإنشاء | end of creation


class StudyAssistant:  # المساعد الكامل | the full assistant
    def __init__(self, cfg: Config, vectorstore, llm, files: Optional[List[str]] = None):  # التهيئة | initializer
        self.cfg = cfg  # الإعدادات | the config
        self.vs = vectorstore  # الفهرس | the index
        self.llm = llm  # موديل الإجابة | the answer model
        self.files = files or []  # أسماء الملفات للفلتر | file names for the filter
        self.memory = build_memory(cfg, llm)  # الذاكرة | the memory
        self._chains: Dict = {}  # chain لكل ملف | one chain per file

    def _chat_chain(self, file: Optional[str]):  # chain المحادثة (بفلتر أو من غير) | chat chain (with or without filter)
        if file not in self._chains:  # لو لسه ما اتبناش | if not built yet
            retriever = build_retriever(self.vs, self.cfg, llm=self.llm, file=file)  # الـ retriever | the retriever
            self._chains[file] = build_chat_chain(self.llm, retriever, self.memory, self.cfg)  # نفس كائن الذاكرة | same memory object
        return self._chains[file]  # رجّع الـ chain | return the chain

    def reset(self) -> None:  # ابدأ محادثة جديدة | start a new conversation
        self.memory.clear()  # امسح الذاكرة | clear the memory

    def history(self) -> List:  # رسايل الذاكرة الحالية | current memory messages
        return self.memory.load_memory_variables({}).get("chat_history", [])  #

    def ask(self, question: str, file: Optional[str] = None) -> Dict:  # اسأل | ask
        lang = self.cfg.answer_language  # لغة الإجابة | answer language
        result = {  # نتيجة افتراضية | default result
            "question": question, "generated_question": question, "answer": "", "sources": [],  # الأساسيات | basics
            "refused": False, "retrieved": [], "error_detail": "", "quota_exceeded": False,  # الحالة | status
        }  # نهاية النتيجة | end of the result
        try:  # جرّب | try
            need = estimate_calls(self.cfg, chat=True, has_history=bool(self.history()))  # كام نداء هيستهلك | how many calls it will use
            get_guard(self.cfg, self.cfg.llm_model).check(need)  # وقّف قبل ما نبدأ لو الميزانية ناقصة | stop before starting if the budget is short
            file = resolve_file(file, self.files)  # مطابقة صارمة أو None | strict match or None
            out = self._chat_chain(file).invoke({"question": question})  # نداء الـ chain | call the chain
            docs = out.get("source_documents", [])  # المقاطع المسترجعة | retrieved chunks
            answer = str(out["answer"]).strip()  # الإجابة | the answer
            result["generated_question"] = out.get("generated_question") or question  # السؤال المستقل | the standalone question
            result["retrieved"] = [(d.metadata.get("source"), d.metadata.get("page")) for d in docs]  # الملف والصفحة | file and page
            if is_refusal(answer):  # الموديل قال مش عارف | the model said it doesn't know
                result["answer"], result["refused"] = NOT_FOUND_TEXT.get(lang, NOT_FOUND_TEXT["English"]), True  # رسالة الرفض | refusal message
            else:  # فيه إجابة | there is an answer
                result["answer"] = answer  # الإجابة | the answer
                result["sources"] = sources_from_docs(docs)  # المصادر | the sources
        except Exception as e:  # أي خطأ | any error
            log.error("ask failed: %r", e)  # سجّل السبب الحقيقي | log the real cause
            quota = note_quota_error(e, self.cfg)  # هل ده خطأ حصة؟ | is it a quota error?
            result["quota_exceeded"] = quota  # علّم النتيجة | flag the result
            result["answer"] = (QUOTA_TEXT if quota else ERROR_TEXT).get(lang, ERROR_TEXT["English"])  # رسالة واضحة للمستخدم | clear message for the user
            result["error_detail"] = repr(e)  # السبب الحقيقي | the real cause
        return result  # رجّع النتيجة | return the result


def format_result(r: Dict) -> str:  # عرض النتيجة بشكل مقروء | readable view of a result
    from .retrieval import format_sources  # عرض المصادر | source formatter
    lines = [f"Q: {r['question']}"]  # السؤال | the question
    if r["generated_question"] != r["question"]:  # لو اتعاد صياغته | if it was rewritten
        lines.append(f"(standalone: {r['generated_question']})")  # اعرض السؤال المستقل | show the standalone question
    lines.append(f"A: {r['answer']}")  # الإجابة | the answer
    if r["sources"]:  # لو فيه مصادر | if there are sources
        lines.append("Sources: " + format_sources(r["sources"]))  # اعرضها | show them
    if r["error_detail"]:  # لو حصل خطأ | if an error happened
        lines.append(f"error: {r['error_detail']}")  # اعرض السبب | show the cause
    return "\n".join(lines)  # ضمّ الأسطر | join the lines
