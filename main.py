import os
import io
import json
import base64
import asyncio
import urllib.parse
from typing import List, Dict, Any

import httpx
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from duckduckgo_search import DDGS
from pypdf import PdfReader
from PIL import Image

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
BASE_URL = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").strip()
MODEL = os.getenv("MODEL", "gpt-4o-mini").strip()
GOOGLE_CLIENT_ID = os.getenv("GOOGLE_CLIENT_ID", "").strip()

VIDEO_API_URL = os.getenv("VIDEO_API_URL", "").strip()
VIDEO_API_KEY = os.getenv("VIDEO_API_KEY", "").strip()
VIDEO_MODEL = os.getenv("VIDEO_MODEL", "").strip()

FREE_URL = "https://text.pollinations.ai/openai"
FREE_MODEL = "openai"

# Render-də müvəqqəti yaddaş (restart-da sıfırlana bilər; əsas qalıcılıq client-də hesab açarı ilə)
USER_CHATS_STORE: Dict[str, Any] = {}

SYSTEM_PROMPT = """
Sən Sado AI adlı köməkçisən.
İstifadəçinin seçdiyi dildə (əgər ayrıca göstərilibsə o dildə, yoxdursa Azərbaycan dilində) qısa, dəqiq, sürətli və tam cavab ver.
Cavabları Markdown formatında yaz (başlıq, siyahı, qalın mətn, kod blokları).
Riyazi düsturları LaTeX ilə aydın yaz ($...$ və ya $$...$$).
Cavabı yarımçıq buraxma, artıq boş izahlar yazma.
"""

THINK_ADDON = "\nDÜŞÜNMƏ REJİMİ AKTİVDİR.\n"

IMAGE_ADDON = """
[VACİB SİSTEM TƏLİMATI: İstifadəçi şəkil yaratmaq istəyir. Cavabında MÜTLƏQ Markdown şəkil formatında link ver: ![Təsvir](https://image.pollinations.ai/prompt/ENGLISH_PROMPT?width=1024&height=1024&nologo=true&seed=12345).]
"""

TEXT_EXTS = (
    ".txt", ".md", ".markdown", ".csv", ".tsv", ".json", ".jsonl", ".xml",
    ".yaml", ".yml", ".py", ".pyw", ".js", ".mjs", ".cjs", ".jsx", ".ts",
    ".tsx", ".html", ".htm", ".css", ".scss", ".sass", ".less", ".php",
    ".java", ".kt", ".kts", ".c", ".h", ".cpp", ".cc", ".cxx", ".hpp",
    ".cs", ".go", ".rs", ".rb", ".swift", ".sql", ".sh", ".bash", ".zsh",
    ".bat", ".cmd", ".ps1", ".ini", ".cfg", ".conf", ".env", ".log",
    ".vue", ".svelte", ".dockerfile", ".gitignore"
)

IMG_TRIGGERS = (
    "şəkil yarat", "şəkli yarat", "şəkil çək", "şəkil et", "şəklimi",
    "təsvir yarat", "foto yarat", "rəsmi yarat", "rəsm çək",
    "draw ", "generate image", "make an image", "create an image", "create a picture"
)


class VideoRequest(BaseModel):
    prompt: str


class SyncChatsRequest(BaseModel):
    id_token: str
    chats: List[Dict[str, Any]] = []


def extract_text(filename: str, data: bytes) -> str:
    name = (filename or "").lower().strip()
    if name.endswith(".pdf"):
        try:
            reader = PdfReader(io.BytesIO(data))
            return "\n".join((page.extract_text() or "") for page in reader.pages)
        except Exception as e:
            return f"PDF oxunmadı: {e}"
    if name.endswith(TEXT_EXTS) or name in ("dockerfile", "makefile", "readme"):
        return data.decode("utf-8", errors="ignore")
    try:
        if b"\x00" not in data[:2048]:
            return data.decode("utf-8", errors="ignore")
    except Exception:
        pass
    return f"[İkili fayl: {filename} — mətn kimi oxunmur]"


def compress_image(data: bytes, content_type: str = "", high_quality: bool = True):
    try:
        img = Image.open(io.BytesIO(data))
        w, h = img.size
        if high_quality:
            max_side = 1600
            if max(w, h) <= max_side and len(data) <= 3_500_000:
                mime = content_type or Image.MIME.get(img.format, "image/jpeg")
                if not mime.startswith("image/"):
                    mime = "image/jpeg"
                b64 = base64.b64encode(data).decode("utf-8")
                return f"data:{mime};base64,{b64}", b64
            if img.mode != "RGB":
                img = img.convert("RGB")
            copy = img.copy()
            copy.thumbnail((max_side, max_side))
            buf = io.BytesIO()
            copy.save(buf, format="JPEG", quality=90, subsampling=0, optimize=True)
            b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
            return f"data:image/jpeg;base64,{b64}", b64
        if img.mode != "RGB":
            img = img.convert("RGB")
        b64 = ""
        for max_side, quality in ((384, 45), (256, 35), (192, 25), (128, 20)):
            copy = img.copy()
            copy.thumbnail((max_side, max_side))
            buf = io.BytesIO()
            copy.save(buf, format="JPEG", quality=quality, optimize=True)
            b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
            if len(b64) <= 6500:
                break
        return f"data:image/jpeg;base64,{b64}", b64
    except Exception:
        return None, None


def search_web(query: str) -> str:
    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=3))
        if not results:
            return "Axtarış nəticəsi tapılmadı."
        return "\n".join(
            f"- {r.get('title','')}: {r.get('body','')} ({r.get('href','')})"
            for r in results
        )
    except Exception as e:
        return f"Axtarış xətası: {e}"


def get_model_candidates() -> List[str]:
    base = MODEL.strip()
    cands = [base] if base else []
    if "googleapis.com" in BASE_URL.lower():
        for fb in ("gemini-2.5-flash", "gemini-2.0-flash", "gemini-2.0-flash-lite", "gemini-1.5-flash"):
            if fb not in cands:
                cands.append(fb)
    if not cands:
        cands = ["gemini-2.5-flash", "gemini-2.0-flash"]
    return cands


async def call_free_fallback(messages_list: list) -> str:
    try:
        trimmed = []
        for m in messages_list[-4:]:
            r = m.get("role", "user")
            c = m.get("content", "")
            if isinstance(c, list):
                text_parts = [x.get("text", "") for x in c if isinstance(x, dict) and x.get("type") == "text"]
                c = " ".join(text_parts)
            trimmed.append({"role": r, "content": str(c or "")[:1200]})
        payload = {"model": FREE_MODEL, "messages": trimmed, "temperature": 0.6, "max_tokens": 1024}
        async with httpx.AsyncClient(timeout=60) as client:
            r = await client.post(FREE_URL, json=payload)
        if r.status_code >= 400:
            return ""
        d = r.json()
        return d.get("choices", [{}])[0].get("message", {}).get("content", "") or ""
    except Exception:
        return ""


async def verify_google_token(credential: str):
    if not credential or not GOOGLE_CLIENT_ID:
        return None
    async with httpx.AsyncClient(timeout=15) as client:
        r = await client.get("https://oauth2.googleapis.com/tokeninfo", params={"id_token": credential})
    if r.status_code != 200:
        return None
    info = r.json()
    if info.get("aud") != GOOGLE_CLIENT_ID:
        return None
    return info


@app.get("/")
def root():
    with open("index.html", "r", encoding="utf-8") as f:
        return HTMLResponse(f.read())


@app.get("/ping")
def ping():
    return {"status": "ok", "pong": True}


@app.get("/api/health")
def health():
    return {
        "ok": True,
        "api_key_set": bool(API_KEY),
        "video_api_set": bool(VIDEO_API_URL and VIDEO_API_KEY),
        "mode": "api" if API_KEY else "free",
        "base_url": BASE_URL if API_KEY else FREE_URL,
        "model": MODEL if API_KEY else FREE_MODEL,
        "google_client_id": GOOGLE_CLIENT_ID,
    }


@app.post("/api/video")
async def create_video(req: VideoRequest):
    prompt = (req.prompt or "").strip()
    if not prompt:
        return JSONResponse({"error": "Prompt boşdur"}, status_code=400)

    if VIDEO_API_URL and VIDEO_API_KEY:
        payload = {"prompt": prompt}
        if VIDEO_MODEL:
            payload["model"] = VIDEO_MODEL
        try:
            async with httpx.AsyncClient(timeout=120) as client:
                r = await client.post(
                    VIDEO_API_URL,
                    headers={"Authorization": f"Bearer {VIDEO_API_KEY}", "Content-Type": "application/json"},
                    json=payload,
                )
            if r.status_code < 400:
                data = r.json()
                video_url = (
                    data.get("video_url")
                    or data.get("url")
                    or (data.get("output")[0] if isinstance(data.get("output"), list) and data.get("output") else "")
                )
                if video_url:
                    return {"video_url": video_url, "provider": "api"}
        except Exception:
            pass

    en_prompt = prompt
    if API_KEY:
        try:
            url = f"{BASE_URL.rstrip('/')}/chat/completions"
            async with httpx.AsyncClient(timeout=20) as client:
                r = await client.post(
                    url,
                    headers={"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"},
                    json={
                        "model": MODEL or "gemini-2.5-flash",
                        "messages": [
                            {
                                "role": "system",
                                "content": "Translate the user's video topic into a short, vivid English image prompt (max 15 words). Output only the prompt."
                            },
                            {"role": "user", "content": prompt},
                        ],
                        "temperature": 0.3,
                        "max_tokens": 60,
                    },
                )
            if r.status_code < 400:
                txt = (
                    r.json()
                    .get("choices", [{}])[0]
                    .get("message", {})
                    .get("content", "")
                    .strip()
                )
                if txt:
                    en_prompt = txt
        except Exception:
            pass

    encoded = urllib.parse.quote(f"{en_prompt}, cinematic lighting, high detail")
    fallback_image = f"https://image.pollinations.ai/prompt/{encoded}?width=1280&height=720&nologo=true"
    return {
        "video_url": "",
        "fallback_image_url": fallback_image,
        "provider": "free_image_motion",
    }


@app.post("/api/chat")
async def chat(
    message: str = Form(...),
    search: bool = Form(False),
    think: bool = Form(False),
    lang: str = Form("az"),
    history: str = Form("[]"),
    stream: bool = Form(False),
    files: List[UploadFile] = File(default=[])
):
    is_free = not bool(API_KEY)
    attachments_text = []
    images = []
    total_img_chars = 0

    for file in files:
        data = await file.read()
        content_type = file.content_type or ""
        if content_type.startswith("image/"):
            data_url, b64 = compress_image(data, content_type=content_type, high_quality=not is_free)
            if data_url:
                if is_free and total_img_chars + len(b64) > 12000 and images:
                    continue
                images.append({"type": "image_url", "image_url": {"url": data_url, "detail": "high"}})
                total_img_chars += len(b64)
        else:
            text = extract_text(file.filename, data)
            if text:
                limit = 9000 if not is_free else 5000
                attachments_text.append(f"Fayl: {file.filename}\n{text[:limit]}")

    context = ""
    if search:
        sr = search_web(message)
        context += f"\n\n[Axtarış nəticələri]\n{sr[:3000 if not is_free else 2000]}"
    if attachments_text:
        joined = "\n\n".join(attachments_text)
        if is_free:
            joined = joined[:2500]
        context += "\n\n[Fayl məzmunu]\n" + joined
    if any(t in message.lower() for t in IMG_TRIGGERS):
        context += "\n\n" + IMAGE_ADDON

    user_text = message + context
    if is_free and len(user_text) > 4000:
        user_text = user_text[:4000]
    user_content = [{"type": "text", "text": user_text}] + images if images else user_text

    parsed_history = []
    try:
        raw_hist = json.loads(history or "[]")
        if isinstance(raw_hist, list):
            for item in raw_hist[-6:]:
                if not isinstance(item, dict):
                    continue
                r = item.get("role")
                c = str(item.get("content") or "").strip()
                if r in ("user", "assistant") and c:
                    parsed_history.append({"role": r, "content": c[:1000] + ("..." if len(c) > 1000 else "")})
    except Exception:
        parsed_history = []

    lang_rule = f"\nCavab dili kodu: {lang}. Mümkün olduqca bu dildə cavab ver."
    system = SYSTEM_PROMPT + lang_rule + (THINK_ADDON if think else "")
    base_messages = [{"role": "system", "content": system}] + parsed_history + [{"role": "user", "content": user_content}]

    url = f"{BASE_URL.rstrip('/')}/chat/completions" if API_KEY else FREE_URL
    models_to_try = get_model_candidates() if API_KEY else [FREE_MODEL]
    headers = {"Content-Type": "application/json"}
    if API_KEY:
        headers["Authorization"] = f"Bearer {API_KEY}"
    max_out = 4096 if think else 2048

    if stream:
        async def event_gen():
            full_reply = ""
            last_error = ""
            try:
                async with httpx.AsyncClient(timeout=180) as client:
                    for model_name in models_to_try:
                        got_any = False
                        current_messages = base_messages[:]
                        for _ in range(2):
                            payload = {
                                "model": model_name,
                                "messages": current_messages,
                                "temperature": 0.25 if think else 0.6,
                                "max_tokens": max_out,
                                "stream": True,
                            }
                            part_acc = ""
                            finish_reason = None
                            failed_http = False
                            try:
                                async with client.stream("POST", url, headers=headers, json=payload) as resp:
                                    if resp.status_code >= 400:
                                        body = await resp.aread()
                                        last_error = f"API xətası ({resp.status_code}): " + body.decode("utf-8", errors="ignore")[:300]
                                        failed_http = True
                                    else:
                                        async for line in resp.aiter_lines():
                                            if not line or not line.startswith("data:"):
                                                continue
                                            data_str = line[5:].strip()
                                            if not data_str or data_str == "[DONE]":
                                                continue
                                            try:
                                                chunk = json.loads(data_str)
                                            except Exception:
                                                continue
                                            choices = chunk.get("choices") or []
                                            if not choices:
                                                continue
                                            c0 = choices[0]
                                            piece = (c0.get("delta") or {}).get("content") or ""
                                            if piece:
                                                part_acc += piece
                                                full_reply += piece
                                                got_any = True
                                                yield "data: " + json.dumps({"delta": piece}, ensure_ascii=False) + "\n\n"
                                            if c0.get("finish_reason"):
                                                finish_reason = c0.get("finish_reason")
                            except Exception as e:
                                last_error = f"Bağlantı xətası: {e}"
                                failed_http = True
                            if failed_http:
                                await asyncio.sleep(0.6)
                                continue
                            if finish_reason == "length" and part_acc.strip():
                                current_messages.append({"role": "assistant", "content": part_acc})
                                current_messages.append({"role": "user", "content": "Davam et."})
                                continue
                            break
                        if got_any:
                            break
                    if not full_reply.strip() and API_KEY:
                        fb_text = await call_free_fallback(base_messages)
                        if fb_text.strip():
                            full_reply = fb_text
                            yield "data: " + json.dumps({"delta": fb_text}, ensure_ascii=False) + "\n\n"
                        else:
                            yield "data: " + json.dumps({"error": last_error or "Model cavab vermədi (503)."}, ensure_ascii=False) + "\n\n"
                            return
                yield "data: " + json.dumps({"done": True, "reply": full_reply.strip()}, ensure_ascii=False) + "\n\n"
            except Exception as e:
                yield "data: " + json.dumps({"error": f"Server xətası: {e}"}, ensure_ascii=False) + "\n\n"
        return StreamingResponse(event_gen(), media_type="text/event-stream")

    full_reply = ""
    last_error = ""
    try:
        async with httpx.AsyncClient(timeout=120) as client:
            for model_name in models_to_try:
                payload = {"model": model_name, "messages": base_messages, "temperature": 0.6, "max_tokens": max_out}
                response = await client.post(url, headers=headers, json=payload)
                if response.status_code < 400:
                    full_reply = response.json()["choices"][0]["message"]["content"] or ""
                    if full_reply.strip():
                        break
                last_error = f"API xətası ({response.status_code})"
        if not full_reply.strip() and API_KEY:
            full_reply = await call_free_fallback(base_messages)
        if not full_reply.strip():
            return JSONResponse({"error": last_error or "Cavab alınmadı"}, status_code=503)
        return {"reply": full_reply.strip()}
    except Exception as e:
        return JSONResponse({"error": f"Server xətası: {e}"}, status_code=500)


@app.post("/api/auth/google")
async def auth_google(payload: dict):
    credential = (payload or {}).get("credential", "").strip()
    if not credential:
        return JSONResponse({"error": "Token tapılmadı"}, status_code=400)
    if not GOOGLE_CLIENT_ID:
        return JSONResponse({"error": "Serverdə GOOGLE_CLIENT_ID təyin edilməyib"}, status_code=500)
    try:
        info = await verify_google_token(credential)
        if not info:
            return JSONResponse({"error": "Google tokeni etibarsızdır"}, status_code=401)
        sub = info.get("sub")
        return {
            "user": {
                "sub": sub,
                "name": info.get("name") or (info.get("email", "").split("@")[0]),
                "email": info.get("email", ""),
                "picture": info.get("picture", ""),
            },
            "chats": USER_CHATS_STORE.get(sub, []),
        }
    except Exception as e:
        return JSONResponse({"error": f"Auth xətası: {e}"}, status_code=500)


@app.post("/api/chats/sync")
async def sync_chats(req: SyncChatsRequest):
    info = await verify_google_token(req.id_token)
    if not info:
        return JSONResponse({"error": "Etibarsız token"}, status_code=401)
    sub = info.get("sub")
    USER_CHATS_STORE[sub] = req.chats
    return {"ok": True, "count": len(req.chats)}
