import os
import io
import base64
from typing import List

import httpx
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from duckduckgo_search import DDGS
from pypdf import PdfReader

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
Azərbaycan dilində qısa, dəqiq və faydalı cavab ver.
Sənə verilən axtarış nəticələrini və fayl məzmununu istifadə et.
Əmin deyilsənsə, bunu açıq deyə.
"""

THINK_ADDON = """
DÜŞÜNMƏ REJİMİ AKTİVDİR.
Cavab verməzdən əvvəl daxilində addım-addım dərindən düşün:
1) Sualı hissələrə böl və əsas məsələni müəyyən et.
2) Mümkün variantları və məntiqi addımları yoxla.
3) Nəticəni yoxla, səhvləri düzəlt.
Sonra istifadəçiyə aydın, strukturlaşdırılmış və dəqiq cavab ver.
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


def search_web(query: str) -> str:
    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=5))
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
    files: List[UploadFile] = File(default=[])
):
    attachments_text = []
    images = []

    for file in files:
        data = await file.read()
        content_type = file.content_type or ""
        if content_type.startswith("image/"):
            b64 = base64.b64encode(data).decode("utf-8")
            images.append({
                "type": "image_url",
                "image_url": {"url": f"data:{content_type};base64,{b64}"}
            })
        else:
            text = extract_text(file.filename, data)
            if text:
                attachments_text.append(f"Fayl: {file.filename}\n{text[:8000]}")

    context = ""
    if search:
        context += f"\n\n[Axtarış nəticələri]\n{search_web(message)}"
    if attachments_text:
        context += "\n\n[Fayl məzmunu]\n" + "\n\n".join(attachments_text)

    user_text = message + context
    user_content = ([{"type": "text", "text": user_text}] + images) if images else user_text

    system = SYSTEM_PROMPT + (THINK_ADDON if think else "")

    url = f"{BASE_URL.rstrip('/')}/chat/completions" if API_KEY else FREE_URL
    model = MODEL if API_KEY else FREE_MODEL
    headers = {"Content-Type": "application/json"}
    if API_KEY:
        headers["Authorization"] = f"Bearer {API_KEY}"

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user_content},
        ],
        "temperature": 0.3 if think else 0.7,
    }

    try:
        async with httpx.AsyncClient(timeout=120) as client:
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
