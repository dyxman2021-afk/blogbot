"""
Бот-помощник для блога в Telegram.

Что умеет:
  • Пишешь мысль текстом или голосовым -> получаешь готовый пост в своём стиле.
  • Пересылаешь ему посты из своего канала -> он запоминает твой стиль.
  • Отвечаешь (reply) на черновик правкой ("короче", "добавь призыв") -> он переписывает.
  • /again — переписать последний черновик заново.
  • /style — сколько постов-примеров сохранено, /clearstyle — очистить.

Работает только для владельца (OWNER_ID в .env).
"""

import asyncio
import json
import logging
import os
from pathlib import Path

from aiogram import Bot, Dispatcher, F
from aiogram.filters import Command
from aiogram.types import KeyboardButton, Message, ReplyKeyboardMarkup, WebAppInfo
from dotenv import load_dotenv
from openai import AsyncOpenAI

load_dotenv()

BOT_TOKEN = os.getenv("BOT_TOKEN", "")
PROXYAPI_KEY = os.getenv("PROXYAPI_KEY", "")
OWNER_ID = os.getenv("OWNER_ID", "").strip()
OWNER_FILE = Path(__file__).parent / "data" / "owner.txt"
MODEL = os.getenv("MODEL", "anthropic/claude-sonnet-5-5")
STT_MODEL = os.getenv("STT_MODEL", "openai/whisper-1")
BASE_URL = os.getenv("BASE_URL", "https://api.proxyapi.ru/v1")
WEBAPP_URL = os.getenv("WEBAPP_URL", "https://dyxman2021-afk.github.io/blogbot/")

DATA_DIR = Path(__file__).parent / "data"
DATA_DIR.mkdir(exist_ok=True)
STYLE_FILE = DATA_DIR / "style_examples.json"
MAX_EXAMPLES_IN_PROMPT = 20

logging.basicConfig(level=logging.INFO)
bot = Bot(BOT_TOKEN)
dp = Dispatcher()
ai = AsyncOpenAI(api_key=PROXYAPI_KEY, base_url=BASE_URL)

# Последний запрос и черновик — чтобы можно было переписать или поправить
last = {"idea": None, "draft": None, "opts": None}
# Настройки из студии, которые ждут голосового
pending = {"opts": None}

STUDIO_KB = ReplyKeyboardMarkup(
    keyboard=[[KeyboardButton(text="✨ Студия постов", web_app=WebAppInfo(url=WEBAPP_URL))]],
    resize_keyboard=True,
)

FORMATS = {
    "post": "Напиши один готовый пост.",
    "hooks": "Придумай 5 разных цепляющих заголовков/первых строк для поста на эту тему. Пронумеруй.",
    "series": "Напиши серию из 3 связанных постов на эту тему. Раздели их строкой «———». Каждый пост должен цеплять к следующему.",
    "stories": "Напиши текст для 4–6 сторис: коротко, по одной мысли на сторис, пронумеруй. В конце — что поставить на последнюю сторис (опрос, вопрос, ссылка).",
}
TONES = {
    "live": "Тон живой и разговорный, как будто рассказываешь другу.",
    "expert": "Тон экспертный и уверенный: конкретика, примеры, без воды.",
    "sell": "Тон продающий, но без давления: боль читателя → решение → почему это работает.",
    "story": "Подай через историю: ситуация, поворот, вывод.",
    "bold": "Тон дерзкий и прямой: смелая позиция, можно спорить с привычными мнениями.",
}
LENGTHS = {
    "short": "Длина: коротко, до 500 знаков.",
    "medium": "Длина: средняя, примерно 800–1500 знаков.",
    "long": "Длина: лонгрид, до 3000 знаков, с подзаголовками или абзацами-блоками.",
}


# ---------- хранение примеров стиля ----------

def load_examples() -> list[str]:
    if STYLE_FILE.exists():
        return json.loads(STYLE_FILE.read_text(encoding="utf-8"))
    return []


def save_examples(items: list[str]) -> None:
    STYLE_FILE.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")


# ---------- нейросеть ----------

def system_prompt() -> str:
    examples = load_examples()[-MAX_EXAMPLES_IN_PROMPT:]
    base = (
        "Ты пишешь посты для Telegram-канала автора. Пиши от его лица, живо и по-человечески, "
        "как будто он сам рассказывает другу. Никакого канцелярита и «нейросетевого» стиля: "
        "без рубленых коротких фраз через точку, без шаблонных вступлений и пафосных итогов, "
        "без лишних эмодзи и хэштегов, если их нет в примерах. "
        "Сохраняй мысль автора, не выдумывай факты, цифры и истории, которых он не говорил. "
        "Верни только текст поста, без пояснений."
    )
    if examples:
        joined = "\n\n---\n\n".join(examples)
        base += (
            "\n\nВот посты автора. Повтори его манеру: длину, ритм, лексику, "
            "обращение к читателю, оформление:\n\n" + joined
        )
    return base


async def ask_ai(messages: list[dict]) -> str:
    resp = await ai.chat.completions.create(
        model=MODEL,
        messages=[{"role": "system", "content": system_prompt()}, *messages],
        max_tokens=2000,
    )
    return resp.choices[0].message.content.strip()


async def write_post(idea: str, opts: dict | None = None) -> str:
    if not opts:
        return await ask_ai([{"role": "user", "content": f"Напиши пост по этой мысли:\n\n{idea}"}])
    parts = [
        FORMATS.get(opts.get("format"), FORMATS["post"]),
        TONES.get(opts.get("tone"), TONES["live"]),
        LENGTHS.get(opts.get("length"), LENGTHS["medium"]),
        "Эмодзи можно, немного и по делу." if opts.get("emoji") else "Без эмодзи.",
        "В конце добавь призыв: вопрос к читателю или действие." if opts.get("cta") else "Без призыва в конце.",
    ]
    task = " ".join(parts)
    return await ask_ai([{"role": "user", "content": f"{task}\n\nМысль автора:\n{idea}"}])


async def edit_post(draft: str, instruction: str) -> str:
    return await ask_ai([
        {"role": "user", "content": f"Вот черновик поста:\n\n{draft}"},
        {"role": "user", "content": f"Перепиши его с учётом правки: {instruction}"},
    ])


async def transcribe(message: Message) -> str:
    file = await bot.get_file(message.voice.file_id)
    path = DATA_DIR / "voice.ogg"
    await bot.download_file(file.file_path, destination=path)
    with open(path, "rb") as f:
        result = await ai.audio.transcriptions.create(model=STT_MODEL, file=f)
    return result.text


# ---------- доступ только владельцу ----------

def owner_id() -> str:
    if OWNER_ID:
        return OWNER_ID
    if OWNER_FILE.exists():
        return OWNER_FILE.read_text().strip()
    return ""


def is_owner(message: Message) -> bool:
    oid = owner_id()
    return bool(oid) and str(message.from_user.id) == oid


@dp.message(Command("start"))
async def start(message: Message):
    if not owner_id():
        # Первый, кто нажал /start, становится владельцем
        OWNER_FILE.write_text(str(message.from_user.id))
    if not is_owner(message):
        return
    await message.answer(
        "Привет! Кидай мысль текстом или голосовым — сделаю пост.\n"
        "Или открой ✨ Студию постов кнопкой внизу — там можно выбрать формат и настроение.\n\n"
        "Чтобы я писал как ты, перешли мне 10–20 своих лучших постов из канала.\n"
        "Правки: ответь на черновик (reply) и напиши, что поменять.\n"
        "/again — переписать заново\n/style — сколько примеров стиля\n/clearstyle — очистить примеры",
        reply_markup=STUDIO_KB,
    )


@dp.message(Command("style"))
async def style_info(message: Message):
    if is_owner(message):
        await message.answer(f"Сохранено примеров стиля: {len(load_examples())}")


@dp.message(Command("clearstyle"))
async def style_clear(message: Message):
    if is_owner(message):
        save_examples([])
        await message.answer("Примеры стиля очищены.")


@dp.message(Command("again"))
async def again(message: Message):
    if not is_owner(message):
        return
    if not last["idea"]:
        await message.answer("Пока нечего переписывать — сначала пришли мысль.")
        return
    await make_and_send(message, last["idea"], last["opts"])


async def make_and_send(message: Message, idea: str, opts: dict | None = None):
    wait = await message.answer("Пишу…")
    try:
        post = await write_post(idea, opts)
    except Exception as e:
        logging.exception("AI error")
        await wait.edit_text(f"Не получилось: {e}")
        return
    last["idea"], last["draft"], last["opts"] = idea, post, opts
    await wait.delete()
    await message.answer(post)


@dp.message(F.web_app_data)
async def from_studio(message: Message):
    """Данные из мини-приложения «Студия постов»."""
    if not is_owner(message):
        return
    try:
        data = json.loads(message.web_app_data.data)
    except (ValueError, TypeError):
        await message.answer("Не смог прочитать данные из студии, попробуй ещё раз.")
        return
    if data.get("mode") == "voice":
        pending["opts"] = data
        await message.answer("🎤 Жду голосовое — запиши мысль, и я сделаю текст с настройками из студии.")
        return
    idea = (data.get("idea") or "").strip()
    if not idea:
        await message.answer("Студия прислала пустую мысль 🤔")
        return
    await make_and_send(message, idea, data)


@dp.message(F.forward_origin)
async def save_forwarded(message: Message):
    """Пересланный пост из канала -> пример стиля."""
    if not is_owner(message):
        return
    text = message.text or message.caption
    if not text:
        return
    items = load_examples()
    items.append(text)
    save_examples(items)
    await message.answer(f"Запомнил ✍️ Примеров стиля: {len(items)}")


@dp.message(F.voice)
async def voice(message: Message):
    if not is_owner(message):
        return
    try:
        text = await transcribe(message)
    except Exception as e:
        logging.exception("STT error")
        await message.answer(f"Не смог распознать голосовое: {e}")
        return
    await message.answer(f"Распознал: {text}")
    if pending["opts"]:
        opts, pending["opts"] = pending["opts"], None
        await make_and_send(message, text, opts)
        return
    await handle_text(message, text)


@dp.message(F.text)
async def text_msg(message: Message):
    if not is_owner(message):
        return
    await handle_text(message, message.text)


async def handle_text(message: Message, text: str):
    # Ответ на черновик бота = правка этого черновика
    replied = message.reply_to_message
    if replied and replied.from_user and replied.from_user.id == bot.id and replied.text:
        wait = await message.answer("Правлю…")
        try:
            post = await edit_post(replied.text, text)
        except Exception as e:
            logging.exception("AI error")
            await wait.edit_text(f"Не получилось: {e}")
            return
        last["draft"] = post
        await wait.delete()
        await message.answer(post)
        return
    await make_and_send(message, text)


async def main():
    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())
