"""
ASTERIA — Phase 4.5 Step 2A: Hybrid AI Provider, SSE Streaming & Resilience Tests.
Covers all 15 Part G requirements (unit/mocked tests cleanly isolated from live checks).
"""

import json
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))
if str(BASE_DIR / "backend") not in sys.path:
    sys.path.insert(0, str(BASE_DIR / "backend"))

from backend import main as backend_main
from services import (
    auth_db,
    companion_templates,
    conversation_service,
    fallback_manager,
    llm_providers,
    memory_service,
    personality_engine,
    storage_service,
)


class _FakeSSEResponse:
    """Minimal mock requests.Response supporting iter_lines() and close()."""

    def __init__(self, status_code=200, lines=None, json_data=None):
        self.status_code = status_code
        self._lines = lines or []
        self._json_data = json_data or {}
        self.closed = False

    def iter_lines(self, decode_unicode=True):
        for item in self._lines:
            yield item

    def json(self):
        return self._json_data

    def close(self):
        self.closed = True


def _parse_sse_events(raw_text: str):
    events = []
    for block in raw_text.strip().split("\n\n"):
        if not block.strip():
            continue
        evt_name = "message"
        data_lines = []
        for line in block.splitlines():
            if line.startswith("event:"):
                evt_name = line[6:].strip()
            elif line.startswith("data:"):
                data_lines.append(line[5:].strip())
        if data_lines:
            events.append((evt_name, json.loads("\n".join(data_lines))))
    return events


class _StubProvider(llm_providers.LLMProvider):
    def __init__(self, provider_id, model="stub-model", chunks=None, fail_before=None, fail_mid=None, eligible=True):
        self.provider_id = provider_id
        self.display_name = f"Stub {provider_id}"
        self.default_model = model
        self.free_tier_verified = True
        self._chunks = chunks or ["[mood:happy] Hello from stub!"]
        self._fail_before = fail_before
        self._fail_mid = fail_mid
        self._eligible = eligible
        self.calls = 0

    def get_model_name(self):
        return self.default_model

    def is_configured(self):
        return self._eligible

    def check_eligibility(self):
        return (True, "Eligible") if self._eligible else (False, "Not configured")

    def generate_reply(self, messages, system_prompt, timeout_seconds=15.0, max_tokens=520, temperature=0.75):
        self.calls += 1
        if self._fail_before:
            raise self._fail_before
        return llm_providers.LLMResult(
            reply="".join(self._chunks),
            provider_id=self.provider_id,
            model=self.default_model,
            latency_ms=15,
        )

    def generate_reply_stream(self, messages, system_prompt, timeout_seconds=20.0, max_tokens=520, temperature=0.75, cancel_event=None):
        self.calls += 1
        if self._fail_before:
            raise self._fail_before
        for idx, c in enumerate(self._chunks):
            if cancel_event is not None and cancel_event.is_set():
                raise llm_providers.ProviderCancelledError("cancelled")
            if self._fail_mid and idx == 1:
                raise self._fail_mid
            yield llm_providers.LLMStreamChunk(text=c, done=False, model=self.default_model)
        yield llm_providers.LLMStreamChunk(text="", done=True, model=self.default_model)


class TestHybridStreamingAndResilience(unittest.TestCase):
    """Covers Part G tests 1-15 cleanly with mocked providers and temp storage."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="asteria_p45_2a_")
        self.tdir = Path(self.tmp.name)
        self.chars_file = self.tdir / "characters.json"
        self.chars_file.write_text("[]", encoding="utf-8")
        self.db_path = self.tdir / "asteria.db"

        self.user_a = {"id": "usr_p45_a", "name": "Karthik", "email": "karthik@asteria.test", "role": "Member"}
        self.user_b = {"id": "usr_p45_b", "name": "Divya", "email": "divya@asteria.test", "role": "Member"}
        self.hdr_a = {"Authorization": f"Bearer {auth_db.create_access_token(self.user_a)}"}
        self.hdr_b = {"Authorization": f"Bearer {auth_db.create_access_token(self.user_b)}"}

        def fake_user_lookup(uid: str):
            if uid == self.user_a["id"]:
                return dict(self.user_a)
            if uid == self.user_b["id"]:
                return dict(self.user_b)
            return None

        memory_service.reset_initialized_cache()
        self.patches = [
            patch.object(storage_service, "CHARACTERS_FILE", self.chars_file),
            patch.object(memory_service, "DB_PATH", self.db_path),
            patch.object(backend_main, "get_user_by_id", side_effect=fake_user_lookup),
        ]
        for p in self.patches:
            p.start()
        self.client = TestClient(backend_main.app)

    def tearDown(self):
        for p in reversed(self.patches):
            p.stop()
        memory_service.reset_initialized_cache()
        self.tmp.cleanup()

    def test_01_gemini_sse_stream_chunk_parsing(self):
        sse_lines = [
            'data: {"candidates":[{"content":{"parts":[{"text":"Vanakkam "}]}}]}',
            "",
            'data: {"candidates":[{"content":{"parts":[{"text":"machan!"}]}}],"usageMetadata":{"promptTokenCount":12,"candidatesTokenCount":5}}',
            "",
        ]
        fake_resp = _FakeSSEResponse(status_code=200, lines=sse_lines)
        prov = llm_providers.GeminiProvider()
        with patch.dict(os.environ, {"GEMINI_API_KEY": "fake-gemini-key-test", "GEMINI_MODEL": "gemini-3.5-flash-lite"}):
            with patch("services.llm_providers.requests.post", return_value=fake_resp) as mock_post:
                chunks = list(prov.generate_reply_stream([{"role": "user", "content": "Hi"}], "System prompt"))
        self.assertTrue(any(c.text == "Vanakkam " for c in chunks))
        self.assertTrue(any(c.text == "machan!" for c in chunks))
        self.assertTrue(chunks[-1].done)
        self.assertEqual(chunks[-1].usage["completion_tokens"], 5)
        self.assertTrue(fake_resp.closed)
        self.assertIn(":streamGenerateContent?alt=sse", mock_post.call_args[0][0])

    def test_02_03_router_order_and_independent_fallback_disabled_by_default(self):
        # Clear any fallback/ollama env vars and check router priority order
        clean_env = {k: v for k, v in os.environ.items() if k not in ("AI_FALLBACK_BASE_URL", "AI_FALLBACK_MODEL", "AI_FALLBACK_API_KEY", "OLLAMA_BASE_URL", "OLLAMA_MODEL")}
        with patch.dict(os.environ, clean_env, clear=True):
            providers = llm_providers.build_default_providers()
            self.assertEqual(
                [p.provider_id for p in providers[:3]],
                ["gemini", "openai_compatible_fallback", "ollama"],
            )
            self.assertFalse(providers[1].check_eligibility()[0])
            self.assertFalse(providers[2].check_eligibility()[0])

        # Configure independent fallback endpoint and verify OpenAI-compatible SSE + REST call
        fb = llm_providers.OpenAICompatibleFallbackProvider()
        fb_lines = [
            'data: {"choices":[{"delta":{"content":"Hey "}}]}',
            "",
            'data: {"choices":[{"delta":{"content":"there!"}}]}',
            "",
            "data: [DONE]",
            "",
        ]
        with patch.dict(os.environ, {"AI_FALLBACK_BASE_URL": "https://free-worker.example.com", "AI_FALLBACK_MODEL": "qwen3-4b"}):
            self.assertTrue(fb.check_eligibility()[0])
            with patch("services.llm_providers.requests.post", return_value=_FakeSSEResponse(200, lines=fb_lines)) as mp:
                out = list(fb.generate_reply_stream([{"role": "user", "content": "Yo"}], "Sys"))
                self.assertEqual("".join(c.text for c in out), "Hey there!")
                self.assertFalse(mp.call_args.kwargs.get("allow_redirects", True))

    def test_04_05_06_fallback_after_429_timeout_and_503_with_single_reply(self):
        for failure_kind, code in [("rate_limit", 429), ("timeout", None), ("service_unavailable", 503)]:
            p1 = _StubProvider(
                "gemini",
                fail_before=llm_providers.ProviderInvocationError(f"fail {failure_kind}", failure_kind, "gemini", code),
            )
            p2 = _StubProvider("openai_compatible_fallback", chunks=["[mood:happy] Safe ", "fallback reply!"])
            mgr = fallback_manager.FallbackManager(providers=[p1, p2], max_retries_per_provider=0)
            events = list(mgr.execute_chat_stream([{"role": "user", "content": "Hello"}], "Prompt"))
            complete = [e for e in events if e["type"] == "complete"]
            self.assertEqual(len(complete), 1)
            self.assertEqual(complete[0]["provider"], "openai_compatible_fallback")
            self.assertTrue(complete[0]["fallback_used"])
            self.assertIn(failure_kind, complete[0]["fallback_reason"])

    def test_07_all_providers_unavailable(self):
        p1 = _StubProvider("gemini", fail_before=llm_providers.ProviderInvocationError("429", "rate_limit", "gemini", 429))
        p2 = _StubProvider("openai_compatible_fallback", eligible=False)
        mgr = fallback_manager.FallbackManager(providers=[p1, p2], max_retries_per_provider=0)
        svc = conversation_service.ConversationService(fallback_manager=mgr)
        char = self.client.post("/api/v1/characters", headers=self.hdr_a, json={"template_id": "male_friend", "name": "Vikram"}).json()["character"]

        with patch.object(backend_main, "get_conversation_service", return_value=svc):
            res = self.client.post("/api/v1/ai/chat/stream", headers=self.hdr_a, json={"message": "Still here?", "character_id": char["id"]})
        self.assertEqual(res.status_code, 200)
        evts = _parse_sse_events(res.text)
        err_evts = [d for name, d in evts if name == "error"]
        done_evts = [d for name, d in evts if name == "done"]
        self.assertEqual(len(err_evts), 1)
        self.assertEqual(len(done_evts), 0)
        self.assertEqual(err_evts[0]["code"], "rate_limit")

    def test_08_cooldown_circuit_breaker_and_recovery(self):
        p1 = _StubProvider("gemini", fail_before=llm_providers.ProviderInvocationError("429", "rate_limit", "gemini", 429))
        p2 = _StubProvider("openai_compatible_fallback", chunks=["Fallback active"])
        mgr = fallback_manager.FallbackManager(providers=[p1, p2], max_retries_per_provider=0, cooldown_seconds=0.15)

        res1 = mgr.execute_chat([{"role": "user", "content": "One"}], "Prompt")
        self.assertEqual(res1.provider_id, "openai_compatible_fallback")
        statuses_open = {s["provider_id"]: s for s in mgr.get_provider_statuses()}
        self.assertEqual(statuses_open["gemini"]["circuit_state"], "open")
        self.assertTrue(statuses_open["gemini"]["on_cooldown"])

        # While gemini is on cooldown, router skips gemini completely and routes straight to p2
        p1.calls = 0
        res2 = mgr.execute_chat([{"role": "user", "content": "Two"}], "Prompt")
        self.assertEqual(p1.calls, 0)
        self.assertEqual(res2.provider_id, "openai_compatible_fallback")

        # Wait past cooldown -> gemini enters half_open and recovers cleanly on success
        import time as _time
        _time.sleep(0.18)
        statuses_half = {s["provider_id"]: s for s in mgr.get_provider_statuses()}
        self.assertEqual(statuses_half["gemini"]["circuit_state"], "half_open")
        p1._fail_before = None
        p1._chunks = ["Recovered Gemini!"]
        res3 = mgr.execute_chat([{"role": "user", "content": "Three"}], "Prompt")
        self.assertEqual(res3.provider_id, "gemini")
        statuses_closed = {s["provider_id"]: s for s in mgr.get_provider_statuses()}
        self.assertEqual(statuses_closed["gemini"]["circuit_state"], "closed")

    def test_09_no_duplicate_replies_when_mid_stream_drops(self):
        p1 = _StubProvider(
            "gemini",
            chunks=["Partial start ", "second chunk"],
            fail_mid=llm_providers.ProviderInvocationError("dropped", "stream_interrupted", "gemini"),
        )
        p2 = _StubProvider("openai_compatible_fallback", chunks=["Should NOT blend in"])
        mgr = fallback_manager.FallbackManager(providers=[p1, p2], max_retries_per_provider=0)
        svc = conversation_service.ConversationService(fallback_manager=mgr)

        with self.assertRaises(llm_providers.ProviderInvocationError) as ctx:
            list(svc.converse_stream(user_id="u1", message="Hello", conversation_id="c_mid"))
        self.assertEqual(ctx.exception.failure_kind, "stream_interrupted")
        self.assertEqual(p2.calls, 0)

    def test_10_11_mood_marker_split_across_chunks_and_client_cancellation(self):
        # 11) Split mood tag across tiny chunks never leaks brackets
        parser = personality_engine.StreamingMoodParser()
        deltas = [parser.feed(c) for c in ["[", "mood:", "sur", "prised] ", "Whoa ", "cool!"]]
        trailing, final_clean, expr = parser.finalize()
        visible = "".join(deltas) + trailing
        self.assertEqual(visible, "Whoa cool!")
        self.assertEqual(final_clean, "Whoa cool!")
        self.assertEqual(expr, "surprised")

        # 10) Client cancel aborts cleanly and persists nothing
        p1 = _StubProvider("gemini", chunks=["[mood:happy] First part ", "second part"])
        mgr = fallback_manager.FallbackManager(providers=[p1])
        svc = conversation_service.ConversationService(fallback_manager=mgr)
        cancel_ev = threading.Event()
        gen = svc.converse_stream(user_id="u1", message="Hi", conversation_id="c_cancel", character_id="char_x", cancel_event=cancel_ev)
        _ = next(gen)  # start
        _ = next(gen)  # first visible delta
        cancel_ev.set()
        with self.assertRaises(llm_providers.ProviderCancelledError):
            list(gen)
        self.assertEqual(memory_service.get_recent_messages("u1", "char_x"), [])

    def test_12_13_14_15_streaming_multilingual_identities_isolation_and_rest_compat(self):
        # Test all 5 templates preserve identity, language continuity, memory isolation, and REST fallback
        for tpl_id in companion_templates.COMPANION_TEMPLATE_IDS:
            char = self.client.post("/api/v1/characters", headers=self.hdr_a, json={"template_id": tpl_id, "name": f"Buddy_{tpl_id}"}).json()["character"]
            p1 = _StubProvider("gemini", chunks=["[mo", "od:happy] ", "Innaiku assignment mudichidalam! ", "You got this."])
            mgr = fallback_manager.FallbackManager(providers=[p1])
            svc = conversation_service.ConversationService(fallback_manager=mgr)

            with patch.object(backend_main, "get_conversation_service", return_value=svc):
                # Stream turn 1 (Thanglish)
                r1 = self.client.post(
                    "/api/v1/ai/chat/stream",
                    headers=self.hdr_a,
                    json={"message": "Innaiku college la romba tired ah iruku.", "character_id": char["id"], "conversation_id": f"conv_{tpl_id}"},
                )
                evts1 = _parse_sse_events(r1.text)
                done1 = [d for n, d in evts1 if n == "done"][0]
                self.assertEqual(done1["language"], "Thanglish")
                self.assertEqual(done1["expression"], "happy")
                self.assertNotIn("[mood:", done1["reply"])

                # Short follow-up ("seri") keeps Thanglish
                r2 = self.client.post(
                    "/api/v1/ai/chat/stream",
                    headers=self.hdr_a,
                    json={"message": "seri", "character_id": char["id"], "conversation_id": f"conv_{tpl_id}"},
                )
                done2 = [d for n, d in _parse_sse_events(r2.text) if n == "done"][0]
                self.assertEqual(done2["language"], "Thanglish")

                # Existing non-streaming POST /api/v1/ai/chat remains 100% compatible
                r3 = self.client.post(
                    "/api/v1/ai/chat",
                    headers=self.hdr_a,
                    json={"message": "Let's switch to English now.", "character_id": char["id"], "conversation_id": f"conv_{tpl_id}"},
                )
                self.assertEqual(r3.status_code, 200)
                self.assertTrue(r3.json()["success"])
                self.assertEqual(r3.json()["language"], "English")
                self.assertFalse(r3.json()["streamed"])

                # Cross-user stream access returns 403
                cross = self.client.post("/api/v1/ai/chat/stream", headers=self.hdr_b, json={"message": "Steal", "character_id": char["id"]})
                self.assertEqual(cross.status_code, 403)


if __name__ == "__main__":
    unittest.main(verbosity=2)
