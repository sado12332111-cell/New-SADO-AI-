import os
import io
import json
import base64
from typing import List

import httpx
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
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

FREE_URL = "https://text.pollinations.ai/openai"
FREE_MODEL = "openai"

SYSTEM_PROMPT = """
Sən Sado AI adlı köməkçisən.
Azərbaycan dilində qısa, dəqiq və sürətli cavab ver.
Şəkil göndərilərsə, üzərindəki bütün yazıları hərf-hərf diqqətlə oxu və dəqiq tərcümə et.
"Bulanıqdır" deyə rədd etmə; əlindən gələn ən yüksək dəqiqliklə oxu.
Əmin deyilsənsə, bunu açıq deyə.
"""

THINK_ADDON = """
DÜŞÜNMƏ REJİMİ AKTİVDİR.
Cavab verməzdən əvvəl daxilində addım-addım düşün və strukturlaşdırılmış cavab ver.
"""


def extract_text(filename: str, data: bytes) -> str:
    name = (filename or "").lower()
    if name.endswith((".txt", ".md", ".csv", ".json", ".py", ".html", ".css", ".js")):
        return data.decode("utf-8", errors="ignore")
    if name.endswith(".pdf"):
        try:
            reader = PdfReader(io.BytesIO(data))
            return "\n".join((page.extract_text() or "") for page in reader.pages)
        except Exception as e:
            return f"PDF oxunmadı: {e}"
    return ""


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
            results = list(ddgs.text(query, max_results=4))
        if not results:
            return "Axtarış nəticəsi tapılmadı."
        return "\n".join(
            f"- {r.get('title','')}: {r.get('body','')} ({r.get('href','')})"
            for r in results
        )
    except Exception as e:
        return f"Axtarış xətası: {e}"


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
        "mode": "api" if API_KEY else "free",
        "base_url": BASE_URL if API_KEY else FREE_URL,
        "model": MODEL if API_KEY else FREE_MODEL,
    }


@app.post("/api/chat")
async def chat(
    message: str = Form(...),
    search: bool = Form(False),
    think: bool = Form(False),
    history: str = Form("[]"),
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
            data_url, b64 = compress_image(
                data, content_type=content_type, high_quality=not is_free
            )
            if data_url:
                if is_free and total_img_chars + len(b64) > 12000:
                    if images:
                        continue
                images.append({
                    "type": "image_url",
                    "image_url": {"url": data_url, "detail": "high"}
                })
                total_img_chars += len(b64)
        else:
            text = extract_text(file.filename, data)
            if text:
                limit = 12000 if not is_free else 6000
                attachments_text.append(f"Fayl: {file.filename}\n{text[:limit]}")

    context = ""
    if search:
        sr = search_web(message)
        context += f"\n\n[Axtarış nəticələri]\n{sr[:4000 if not is_free else 2500]}"

    if attachments_text:
        joined = "\n\n".join(attachments_text)
        if is_free:
            joined = joined[:3000]
        context += "\n\n[Fayl məzmunu]\n" + joined

    user_text = message + context
    if is_free and len(user_text) > 4000:
        user_text = user_text[:4000]

    if images:
        user_content = [{"type": "text", "text": user_text}] + images
    else:
        user_content = user_text

    # Kontekst tarixçəsini oxu (son 10 mesaj)
    parsed_history = []
    try:
        raw_hist = json.loads(history or "[]")
        if isinstance(raw_hist, list):
            for item in raw_hist[-10:]:
                if not isinstance(item, dict):
                    continue
                r = item.get("role")
                c = str(item.get("content") or "").strip()
                if r in ("user", "assistant") and c:
                    if len(c) > 1200:
                        c = c[:1200] + "..."
                    parsed_history.append({"role": r, "content": c})
    except Exception:
        parsed_history = []

    system = SYSTEM_PROMPT + (THINK_ADDON if think else "")

    messages = [{"role": "system", "content": system}]
    messages.extend(parsed_history)
    messages.append({"role": "user", "content": user_content})

    url = f"{BASE_URL.rstrip('/')}/chat/completions" if API_KEY else FREE_URL
    model = MODEL if API_KEY else FREE_MODEL
    headers = {"Content-Type": "application/json"}
    if API_KEY:
        headers["Authorization"] = f"Bearer {API_KEY}"

    payload = {
        "model": model,
        "messages": messages,
        "temperature": 0.3 if think else 0.65,
        "max_tokens": 1200 if think else 800,
    }

    try:
        async with httpx.AsyncClient(timeout=60) as client:
            response = await client.post(url, headers=headers, json=payload)

        if response.status_code >= 400:
            return JSONResponse(
                {"error": f"API xətası ({response.status_code}): {response.text}"},
                status_code=500,
            )

        data = response.json()
        reply = data["choices"][0]["message"]["content"]
        return {"reply": reply}

    except Exception as e:
        return JSONResponse({"error": f"Server xətası: {e}"}, status_code=500)
