"""FastAPI service: GET /health, POST /ask (see API_CONTRACT.md), and a small web page at /."""
import logging
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field, field_validator
from starlette.exceptions import HTTPException as StarletteHTTPException

from .assistant import Assistant
from .config import Settings, load_settings
from .documents import load_chunks
from .llm import ConfigError, LLMClient
from .retrieval import Retriever

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
log = logging.getLogger("policy_qa")
STATIC = Path(__file__).parent / "static"


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)

    @field_validator("question")
    @classmethod
    def not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("question must not be blank")
        return v


def build_assistant(settings: Settings) -> Assistant:
    llm = LLMClient(settings)
    chunks = load_chunks(settings.policies_dir)
    embedder = llm if settings.embedding_model else None
    retriever = Retriever(
        chunks,
        embedder=embedder,
        embedding_model=settings.embedding_model,
        cache_dir=settings.cache_dir,
        top_k=settings.top_k,
    )
    log.info("Loaded %d sections from %s. Retrieval: %s", len(chunks), settings.policies_dir, retriever.mode)
    return Assistant(retriever, llm)


def create_app(assistant: Assistant | None = None, settings: Settings | None = None) -> FastAPI:
    settings = settings or load_settings()
    state: dict = {"assistant": assistant}
    hits: dict[str, deque] = defaultdict(deque)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        if state["assistant"] is None:
            try:
                state["assistant"] = build_assistant(settings)
            except Exception:
                log.exception("Could not build the assistant at startup")
        yield

    app = FastAPI(title="Company Policy Q&A Assistant", lifespan=lifespan)

    def error(status: int, message: str) -> JSONResponse:
        return JSONResponse(status_code=status, content={"error": message})

    @app.exception_handler(RequestValidationError)
    async def validation_error(_: Request, exc: RequestValidationError):
        first = exc.errors()[0] if exc.errors() else {}
        where = ".".join(str(p) for p in first.get("loc", []) if p != "body") or "request"
        return error(422, f"Invalid request: {where}: {first.get('msg', 'invalid value')}")

    @app.exception_handler(StarletteHTTPException)
    async def http_error(_: Request, exc: StarletteHTTPException):
        return error(exc.status_code, str(exc.detail))

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.get("/", include_in_schema=False)
    def home():
        return FileResponse(STATIC / "index.html")

    @app.post("/ask")
    def ask(body: AskRequest, request: Request, response: Response):
        if settings.rate_limit_per_minute > 0:
            ip = (request.headers.get("x-forwarded-for") or (request.client.host if request.client else "?"))
            ip = ip.split(",")[0].strip()
            now, window = time.monotonic(), hits[ip]
            while window and now - window[0] > 60:
                window.popleft()
            if len(window) >= settings.rate_limit_per_minute:
                return error(429, "Too many requests, please wait a minute")
            window.append(now)
        try:
            if state["assistant"] is None:
                state["assistant"] = build_assistant(settings)
            result, trace = state["assistant"].ask_with_trace(body.question)
            response.headers["X-Retrieved-Sections"] = ",".join(trace)  # debugging aid for eval
            return result
        except ConfigError as exc:
            log.error("Configuration error: %s", exc)
            return error(500, str(exc))
        except Exception:
            log.exception("Failed to answer question")
            return error(500, "The model provider is unavailable or returned an error")

    return app


app = create_app()
