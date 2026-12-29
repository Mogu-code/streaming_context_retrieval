"""LLM provider abstraction. Default 'extractive' needs no key or network."""
from __future__ import annotations
import httpx

from app.rag.aggregator import render_context
from app.schemas.retrieval import ContextObject

SYSTEM = ("Answer using ONLY the numbered conversation evidence. If later messages change an earlier decision, "
          "use the latest one and say so; evidence tagged [SUPERSEDED] has been replaced and must not be presented as current. "
          "Cite message IDs in brackets. If the evidence is insufficient, say so.")


class Generator:
    def __init__(self, settings):
        self.s = settings

    async def aclose(self) -> None:      # (a client is created per request today; hook kept for a pooled client)
        return None

    @property
    def provider(self) -> str:
        p = self.s.llm_provider
        return p if p == "extractive" or self.s.llm_api_key else "extractive"

    async def generate(self, query: str, ctx: ContextObject) -> tuple[str, str, str | None]:
        """Returns (answer, provider_used, note)."""
        p = self.s.llm_provider
        if p != "extractive" and not self.s.llm_api_key:
            return self._extractive(query, ctx), "extractive", f"LLM_PROVIDER={p} but LLM_API_KEY unset; used extractive fallback"
        try:
            if p == "openai":
                return await self._openai(query, ctx), "openai", None
            if p == "anthropic":
                return await self._anthropic(query, ctx), "anthropic", None
        except Exception as e:  # noqa: BLE001
            return self._extractive(query, ctx), "extractive", f"{p} call failed ({type(e).__name__}); used extractive fallback"
        return self._extractive(query, ctx), "extractive", "No LLM called: extractive mode returns the retrieved evidence, not a synthesised answer."

    @staticmethod
    def _extractive(query: str, ctx: ContextObject) -> str:
        if not ctx.items:
            return "No relevant evidence found in this session."
        lines = [f"Evidence for: {query}"] + [f"- [{c.message_id}]{' (SUPERSEDED by ' + c.superseded_by + ')' if c.superseded else ''} {c.speaker}: {c.content}" for c in ctx.items]
        return "\n".join(lines)

    def _prompt(self, query: str, ctx: ContextObject) -> str:
        return f"Conversation evidence:\n{render_context(ctx)}\n\nQuestion: {query}"

    async def _openai(self, query, ctx) -> str:
        base = self.s.llm_base_url or "https://api.openai.com/v1"
        async with httpx.AsyncClient(timeout=60) as c:
            r = await c.post(f"{base}/chat/completions", headers={"Authorization": f"Bearer {self.s.llm_api_key}"},
                             json={"model": self.s.llm_model or "gpt-4o-mini",
                                   "messages": [{"role": "system", "content": SYSTEM},
                                                {"role": "user", "content": self._prompt(query, ctx)}]})
            r.raise_for_status()
            return r.json()["choices"][0]["message"]["content"]

    async def _anthropic(self, query, ctx) -> str:
        base = self.s.llm_base_url or "https://api.anthropic.com"
        async with httpx.AsyncClient(timeout=60) as c:
            r = await c.post(f"{base}/v1/messages",
                             headers={"x-api-key": self.s.llm_api_key, "anthropic-version": "2023-06-01"},
                             json={"model": self.s.llm_model or "claude-haiku-4-5", "max_tokens": 500, "system": SYSTEM,
                                   "messages": [{"role": "user", "content": self._prompt(query, ctx)}]})
            r.raise_for_status()
            return "".join(b.get("text", "") for b in r.json()["content"])
