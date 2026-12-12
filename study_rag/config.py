import os  # نظام التشغيل والمتغيرات | OS and environment variables
import getpass  # إدخال المفتاح بشكل مخفي | hidden key input
from dataclasses import dataclass  # لتعريف الإعدادات | to define the config
from pathlib import Path  # التعامل مع المسارات | path handling

SPLITTERS = {"recursive", "character", "token"}  # أنواع التقسيم المسموحة | allowed splitter types
RETRIEVAL_MODES = {"similarity", "mmr", "self_query", "compression"}  # طرق الاسترجاع المسموحة | allowed retrieval modes
CHAIN_TYPES = {"stuff", "map_reduce", "refine"}  # أنواع الـ chain المسموحة | allowed chain types
MEMORY_TYPES = {"buffer", "window", "token_buffer", "summary_buffer"}  # أنواع الذاكرة المسموحة | allowed memory types


@dataclass  # كل الإعدادات في مكان واحد | all settings in one place
class Config:  # صنف الإعدادات | config class
    llm_model: str = "gemini-flash-latest"  # موديل الإجابة (alias) | answer model (alias)
    judge_model: str = ""  # موديل التصحيح، الفاضي = نفس موديل الإجابة | grader model, empty = answer model
    judge_request_limit: int = 0  # حد طلبات موديل التصحيح اليومي، 0 = نفس الحد العام | the grader's daily limit, 0 = same as the general limit
    judge_batch_size: int = 8  # كام إجابة في نداء تصحيح واحد | answers graded per judge call
    embedding_model: str = "models/gemini-embedding-001"  # غيّره = إعادة فهرسة كاملة | changing it means a full re-index
    splitter: str = "recursive"  # recursive أو character أو token | splitter type
    chunk_size: int = 1000  # حجم المقطع (حروف، أو tokens لو token) | chunk size (chars, or tokens for token)
    chunk_overlap: int = 150  # التداخل بين المقاطع | overlap between chunks
    drop_duplicates: bool = True  # شيل المقاطع المكررة | drop duplicate chunks
    retrieval_mode: str = "mmr"  # similarity أو mmr أو self_query أو compression | retrieval mode
    k: int = 4  # عدد المقاطع النهائية | final chunks
    fetch_k: int = 20  # مرشحين قبل MMR | candidates before MMR
    lambda_mult: float = 0.5  # 0 تنوع أقصى و1 تنوع أدنى | 0 = max diversity, 1 = min
    use_metadata_filter: bool = True  # تقييد البحث بملف معين | restrict search to one file
    chain_type: str = "stuff"  # stuff أو map_reduce أو refine | chain type
    memory_type: str = "window"  # buffer أو window أو token_buffer أو summary_buffer | memory type
    memory_k: int = 3  # عدد الأدوار في نافذة الذاكرة | turns kept by window memory
    memory_max_tokens: int = 400  # حد التوكنز للذاكرة | token limit for token memories
    answer_language: str = "English"  # لغة الإجابة | answer language
    temperature: float = 0.0  # صفر لإجابات ثابتة | zero for stable answers
    max_retries: int = 1  # محاولة واحدة للموديل عشان مفيش retry مخفي ياكل الحصة | one LLM attempt, no hidden retries
    embed_max_retries: int = 5  # محاولات الـ Embeddings لو 429 | embedding attempts on 429
    embed_batch_size: int = 16  # مقاطع في كل دفعة Embeddings | chunks per embeddings batch
    embed_delay_s: float = 12.0  # وقت الدفعة الكاملة، حوالي 80 نص في الدقيقة | seconds per full batch, about 80 texts/min
    eval_delay_s: float = 15.0  # استراحة بين أسئلة التقييم | pause between evaluation questions
    daily_request_limit: int = 20  # حد طلبات التوليد اليومي لكل موديل (الخطة المجانية) | daily generation-request limit per model (free tier)
    quota_reserve: int = 2  # هامش أمان لا يُستهلك | safety margin that is never used
    quota_file: str = ""  # ملف العدّاد، الفاضي = جوه output_dir | counter file, empty = inside output_dir
    data_dir: str = "/content/drive/MyDrive/StudyAssistant_EN/data"  # مجلد الـ PDFs | PDF folder
    output_dir: str = "/content/drive/MyDrive/StudyAssistant_EN/outputs"  # مجلد النتائج | results folder
    index_dir: str = "chroma_db"  # مجلد الفهرس المحلي | local index folder
    collection: str = "english_study"  # اسم المجموعة | collection name

    def __post_init__(self) -> None:  # فحص القيم بعد الإنشاء | validate after creation
        checks = [  # قائمة (القيمة، المسموح، الاسم) | list of (value, allowed, name)
            (self.splitter, SPLITTERS, "splitter"),  # فحص المقسّم | check the splitter
            (self.retrieval_mode, RETRIEVAL_MODES, "retrieval_mode"),  # فحص الاسترجاع | check retrieval mode
            (self.chain_type, CHAIN_TYPES, "chain_type"),  # فحص نوع الـ chain | check chain type
            (self.memory_type, MEMORY_TYPES, "memory_type"),  # فحص نوع الذاكرة | check memory type
        ]  # نهاية القائمة | end of the list
        for value, allowed, name in checks:  # لكل فحص | for each check
            if value not in allowed:  # لو القيمة غلط | if the value is wrong
                raise ValueError(f"{name}={value!r} must be one of {sorted(allowed)}")  # خطأ واضح | clear error
        if self.judge_batch_size < 1:  # لازم إجابة واحدة على الأقل في النداء | at least one answer per call
            raise ValueError("judge_batch_size must be at least 1")  # خطأ واضح | clear error
        if self.chunk_overlap >= self.chunk_size:  # التداخل لازم أصغر من الحجم | overlap must be smaller than size
            raise ValueError("chunk_overlap must be smaller than chunk_size")  # خطأ واضح | clear error
        if self.fetch_k < self.k:  # المرشحين لازم يكفوا النتايج | candidates must cover the results
            raise ValueError("fetch_k must be >= k")  # خطأ واضح | clear error
        if self.quota_reserve >= self.daily_request_limit:  # الهامش لازم أصغر من الحد | the reserve must be below the limit
            raise ValueError("quota_reserve must be smaller than daily_request_limit")  # خطأ واضح | clear error


def prepare_environment(cfg: Config) -> None:  # تجهيز الدرايف والمجلدات | prepare Drive and folders
    try:  # جرّب ربط الدرايف | try mounting Drive
        from google.colab import drive  # أداة Colab | Colab helper
        drive.mount("/content/drive")  # اربط الدرايف | mount Drive
    except ImportError:  # لو مش شغال في Colab | not running in Colab
        pass  # كمّل بالمسارات المحلية | continue with local paths
    Path(cfg.data_dir).mkdir(parents=True, exist_ok=True)  # أنشئ مجلد الملفات | create the data folder
    Path(cfg.output_dir).mkdir(parents=True, exist_ok=True)  # أنشئ مجلد النتائج | create the outputs folder


def load_api_key() -> str:  # تحميل مفتاح Gemini | load the Gemini key
    key = (os.environ.get("GOOGLE_API_KEY") or "").strip()  # جرّب متغيرات البيئة | try environment variables
    if key:  # لو موجود | if present
        return key  # استخدمه | use it
    try:  # جرّب Colab Secrets | try Colab Secrets
        from google.colab import userdata  # أسرار Colab | Colab secrets
        key = (userdata.get("GOOGLE_API_KEY") or "").strip()  # اقرأ المفتاح | read the key
        if key:  # لو موجود | if present
            os.environ["GOOGLE_API_KEY"] = key  # ثبّته في البيئة | set it in the environment
            return key  # استخدمه | use it
    except Exception:  # لو مش Colab أو مفيش سر | not Colab or no secret
        pass  # انتقل للإدخال اليدوي | fall back to manual input
    key = getpass.getpass("GOOGLE_API_KEY: ").strip()  # اطلب المفتاح يدوياً | ask for the key
    if key:  # لو اتكتب | if typed
        os.environ["GOOGLE_API_KEY"] = key  # ثبّته في البيئة | set it in the environment
    return key  # رجّع المفتاح | return the key
