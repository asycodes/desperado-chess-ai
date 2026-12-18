"""Both ways to write commentary with a scripted model, and the HTTP client against a mock transport. No real LLM calls.
"""

import asyncio
import json

import httpx
import pytest
from pydantic import SecretStr

from app.agent import (AGENT_PROMPT, GROQ_URL, SYSTEM_PROMPT, AgentError, AgentTimeout, InvalidAnswer, LLMReply,
                       OpenAICompatibleClient, ProviderError, ToolCall, make_llm_client, parse_answer,
                       write_from_facts, write_with_tools)
from app.commentary import MAX_HEADLINE_LENGTH, MAX_QUIP_LENGTH
from app.main import Settings
from app.mcp_server import build_context
from app.models import WebhookPayload
from test_analysis import FakeEvaluator


ANSWER = {"headline": "P2 takes it", "quips": [{"player": "P1", "angle": "stat:blunders", "text": "Ouch."},
                                              {"player": "P2", "angle": "stat:checkmates", "text": "Neat."}]}
FINAL = LLMReply(json.dumps(ANSWER))


class ScriptedLLM:
    """Plays back replies in order and records what it was sent. An exception in the script is raised."""

    def __init__(self, *script):
        self.script = list(script)
        self.requests: list[tuple[list[dict], list[dict]]] = []

    async def complete(self, messages, tools):
        self.requests.append((list(messages), tools))   # copied: the agent keeps appending to its list
        step = self.script.pop(0)
        if isinstance(step, Exception):
            raise step
        return step


def calls(*requested: tuple[str, dict | None]) -> LLMReply:
    return LLMReply(tool_calls=tuple(ToolCall(f"call-{i}", name, args) for i, (name, args) in enumerate(requested)))


@pytest.fixture
def ctx(sample_payload):
    return build_context(WebhookPayload.model_validate(sample_payload).match, FakeEvaluator({}))


# ---------- the agent loop ----------

async def test_tool_calls_run_through_mcp_and_results_go_back_to_the_model(ctx):
    llm = ScriptedLLM(calls(("get_overview", {}), ("player_stats", {"player": "P2"})), FINAL)

    result = await write_with_tools(ctx, llm)

    assert result.commentary.model_dump() == ANSWER
    assert [(r.tool, r.arguments) for r in result.tool_results] == [("get_overview", {}),
                                                                    ("player_stats", {"player": "P2"})]
    assert result.tool_results[0].result["players"][1]["score"] == 16
    assert result.tool_results[1].result["moves"] == 5

    assistant, *tool_messages = llm.requests[1][0][2:]
    assert [c["id"] for c in assistant["tool_calls"]] == [m["tool_call_id"] for m in tool_messages]
    assert [json.loads(m["content"]) for m in tool_messages] == [r.result for r in result.tool_results]


async def test_model_gets_the_prompt_and_all_tools_but_no_real_names(ctx):
    llm = ScriptedLLM(calls(("get_overview", {}), ("key_moments", {"player": "P2"})), FINAL)
    await write_with_tools(ctx, llm)

    messages, tools = llm.requests[0]
    assert messages[0] == {"role": "system", "content": AGENT_PROMPT}
    by_name = {t["function"]["name"]: t["function"] for t in tools}
    assert set(by_name) == {"get_overview", "player_stats", "key_moments", "explain_moment", "analyse_position"}
    assert by_name["player_stats"]["parameters"]["required"] == ["player"]
    assert "Alice" not in str(llm.requests) and "Bob" not in str(llm.requests)


async def test_loop_stops_at_the_tool_call_limit_and_asks_for_the_answer(ctx):
    overview = ("get_overview", {})
    llm = ScriptedLLM(calls(overview, overview), calls(overview, overview), FINAL)

    result = await write_with_tools(ctx, llm, max_tool_calls=3)

    assert result.commentary.headline == "P2 takes it"
    assert ["error" in r.result for r in result.tool_results] == [False, False, False, True]
    messages, tools = llm.requests[-1]
    assert len(llm.requests) == 3 and tools == []
    assert sum(m["role"] == "tool" for m in messages) == 4   # the skipped call is answered too


async def test_more_tool_calls_after_the_limit_are_an_error(ctx):
    overview = calls(("get_overview", {}))
    with pytest.raises(InvalidAnswer):
        await write_with_tools(ctx, ScriptedLLM(overview, overview), max_tool_calls=1)


async def test_bad_tool_calls_are_reported_back_to_the_model(ctx):
    llm = ScriptedLLM(calls(("delete_match", {}), ("player_stats", None), ("player_stats", {}),
                            ("player_stats", {"player": "P9"})), FINAL)

    result = await write_with_tools(ctx, llm)

    assert all(r.result["error"] for r in result.tool_results) and len(result.tool_results) == 4


async def test_slow_model_times_out(ctx):
    class SlowLLM:
        async def complete(self, messages, tools):
            await asyncio.sleep(30)

    with pytest.raises(AgentTimeout, match="0.1 seconds"):
        await write_with_tools(ctx, SlowLLM(), timeout_seconds=0.1)


async def test_malformed_answer_gets_one_retry_without_tools(ctx):
    llm = ScriptedLLM(LLMReply("P2 won, what a match!"), FINAL)
    assert (await write_with_tools(ctx, llm)).commentary.model_dump() == ANSWER
    assert llm.requests[1][1] == []


async def test_malformed_answer_twice_raises(ctx):
    with pytest.raises(InvalidAnswer):
        await write_with_tools(ctx, ScriptedLLM(LLMReply('{"headline": '), LLMReply('{"headline": "x"}')))


async def test_provider_error_reaches_the_caller_unwrapped(ctx):
    with pytest.raises(ProviderError) as e:
        await write_with_tools(ctx, ScriptedLLM(calls(("get_overview", {})), ProviderError("rate limited", 429)))
    assert e.value.status_code == 429
    assert isinstance(e.value, AgentError)


# ---------- facts up front ----------

def limited(retry_after: float | None) -> ProviderError:
    return ProviderError("rate limited", 429, retry_after)


async def test_all_facts_are_sent_in_one_request_without_tools(ctx):
    llm = ScriptedLLM(FINAL)
    result = await write_from_facts(ctx, llm)

    assert result.commentary.model_dump() == ANSWER
    assert result.tool_calls == 5 and not result.retried      # the overview, plus stats and key moments for 2 players
    ((messages, tools),) = llm.requests
    assert tools == [] and messages[0] == {"role": "system", "content": SYSTEM_PROMPT}
    p1, p2 = json.loads(messages[1]["content"].split("\n\n")[1])
    assert p2["player"] == "P2" and p2["score"] == 16 and p2["rank"] == 1
    assert p2["angles"]["stat:moves"] == 5 and p2["angles"]["stat:checkmate"] is True
    assert all(p1["angles"].values()) and all(p2["angles"].values())   # zeros and nulls can't be joked about


async def test_facts_leave_out_names_positions_and_moves(ctx):
    llm = ScriptedLLM(FINAL)
    await write_from_facts(ctx, llm)
    sent = llm.requests[0][0][1]["content"]
    assert not any(text in sent for text in ("Alice", "Bob", "fen", "move_played", "Qh4#"))


async def test_malformed_answer_is_sent_back_once(ctx):
    llm = ScriptedLLM(LLMReply("P2 won!"), FINAL)
    result = await write_from_facts(ctx, llm)
    assert result.commentary.model_dump() == ANSWER and result.retried
    assert "not JSON" in llm.requests[1][0][-1]["content"]

    with pytest.raises(InvalidAnswer) as e:
        await write_from_facts(ctx, ScriptedLLM(LLMReply("no"), LLMReply("still no")))
    assert e.value.retried and e.value.tool_calls == 5


@pytest.mark.parametrize("second", [limited(None), ProviderError("down", 503), LLMReply("oops")])
async def test_first_answer_is_kept_when_the_retry_fails(ctx, second):
    result = await write_from_facts(ctx, ScriptedLLM(FINAL, second), find_problems=lambda draft, facts: ["too dull"])
    assert result.commentary.model_dump() == ANSWER and result.retried


async def test_first_answer_is_kept_when_the_retry_times_out(ctx):
    class SlowRetry:
        requests = 0

        async def complete(self, messages, tools):
            self.requests += 1
            if self.requests > 1:
                await asyncio.sleep(30)
            return FINAL

    result = await write_from_facts(ctx, SlowRetry(), find_problems=lambda draft, facts: ["too dull"],
                                    timeout_seconds=0.5)
    assert result.commentary.model_dump() == ANSWER and result.retried


async def test_short_rate_limit_is_waited_out(ctx):
    llm = ScriptedLLM(limited(0.05), FINAL)
    result = await write_from_facts(ctx, llm)
    assert result.commentary.model_dump() == ANSWER and not result.retried   # the answer itself wasn't a problem
    assert llm.requests[0] == llm.requests[1]


@pytest.mark.parametrize("script, requests", [
    ([limited(19)], 1),                    # would leave too little of the 20 seconds
    ([limited(None)], 1),                  # no idea how long to wait
    ([limited(0.01), limited(0.01)], 2),   # waits only once
    ([ProviderError("down", 503, 0.01)], 1)])
async def test_other_rate_limits_and_errors_fail_at_once(ctx, script, requests):
    llm = ScriptedLLM(*script)
    with pytest.raises(ProviderError):
        await asyncio.wait_for(write_from_facts(ctx, llm), timeout=5)
    assert len(llm.requests) == requests


# ---------- parsing the answer ----------

@pytest.mark.parametrize("wrap", ["{}", "```json\n{}\n```", "Here you go {{:\n{}\nEnjoy!",
                                  '<think>{{"headline": "draft", "quips": []}}</think>{}'])
def test_answer_is_found_inside_other_text(wrap):
    assert parse_answer(wrap.format(json.dumps(ANSWER, indent=1))).model_dump() == ANSWER


@pytest.mark.parametrize("text", ["", "no json", "[]", '{"headline": 1, "quips": []}',
                                  '{"headline": "x", "quips": [{"player": "P1"}]}'])
def test_answers_in_the_wrong_shape_are_rejected(text):
    with pytest.raises(InvalidAnswer):
        parse_answer(text)


# ---------- the HTTP client ----------

def client_for(handler, api_key: str | None = "test-key") -> OpenAICompatibleClient:
    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return OpenAICompatibleClient(http, "http://llm.test/v1/", "test-model", api_key)


def message_response(**message) -> httpx.Response:
    return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", **message}}]})


async def test_client_sends_tools_and_reads_tool_calls():
    seen = []

    def handler(request):
        seen.append(request)
        return message_response(content=None, tool_calls=[
            {"id": "a", "type": "function", "function": {"name": "player_stats", "arguments": '{"player": "P1"}'}},
            {"id": "b", "type": "function", "function": {"name": "get_overview", "arguments": "null"}},
            {"id": "c", "type": "function", "function": {"name": "get_overview", "arguments": "{oops"}}])

    tools = [{"type": "function", "function": {"name": "player_stats"}}]
    reply = await client_for(handler).complete([{"role": "user", "content": "hi"}], tools)

    assert [c.arguments for c in reply.tool_calls] == [{"player": "P1"}, {}, None]
    assert str(seen[0].url) == "http://llm.test/v1/chat/completions"
    assert seen[0].headers["Authorization"] == "Bearer test-key"
    body = json.loads(seen[0].content)
    assert body["model"] == "test-model" and body["tools"] == tools and "response_format" not in body


async def test_client_uses_json_mode_when_there_are_no_tools():
    def handler(request):
        body = json.loads(request.content)
        assert body["response_format"] == {"type": "json_object"} and "tools" not in body
        assert "Authorization" not in request.headers
        return message_response(content="{}")

    assert await client_for(handler, api_key=None).complete([], []) == LLMReply("{}")


@pytest.mark.parametrize("error, shown", [
    ({"code": "tool_use_failed", "message": "bad key test-key"}, " (tool_use_failed)"),
    ({"code": "test-key"}, ""), ({"code": 400}, ""), ({}, ""), ("test-key", "")])
async def test_only_the_providers_error_code_is_shown(error, shown):
    client = client_for(lambda request: httpx.Response(400, json={"error": error}))
    with pytest.raises(ProviderError) as e:
        await client.complete([], [])
    assert str(e.value) == f"The LLM provider answered HTTP 400{shown}"


@pytest.mark.parametrize("status, text", [(429, "rate-limiting"), (401, "HTTP 401"), (503, "HTTP 503")])
async def test_http_errors_are_clear_and_never_contain_the_key(status, text):
    client = client_for(lambda request: httpx.Response(status, text="bad key test-key"))
    with pytest.raises(ProviderError, match=text) as e:
        await client.complete([], [])
    assert e.value.status_code == status
    assert "test-key" not in str(e.value)


@pytest.mark.parametrize("header, seconds", [("7", 7), ("1.5", 1.5), ("Wed, 21 Oct 2026 07:28:00 GMT", None),
                                             ("-3", None), ("nan", None), (None, None)])
async def test_rate_limit_error_carries_the_wait(header, seconds):
    headers = {"retry-after": header} if header else {}
    with pytest.raises(ProviderError) as e:
        await client_for(lambda request: httpx.Response(429, headers=headers)).complete([], [])
    assert e.value.retry_after == seconds


async def test_unreachable_provider_is_a_provider_error():
    def handler(request):
        raise httpx.ConnectError("refused")

    with pytest.raises(ProviderError, match="Could not reach") as e:
        await client_for(handler).complete([], [])
    assert e.value.status_code is None


@pytest.mark.parametrize("response", [{"text": "<html>"}, {"json": {"choices": []}}, {"json": []},
                                      {"json": {"choices": [{"message": None}]}}])
async def test_unexpected_response_format_is_a_provider_error(response):
    with pytest.raises(ProviderError, match="unexpected format"):
        await client_for(lambda request: httpx.Response(200, **response)).complete([], [])


# ---------- settings ----------

def settings(**values) -> Settings:
    return Settings(_env_file=None, coach_secret="test-secret", **values)


def test_llm_is_off_by_default(monkeypatch):
    for name in ("LLM_PROVIDER", "LLM_MODEL", "GROQ_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    assert make_llm_client(settings(), httpx.AsyncClient()) is None


async def test_providers_use_their_own_url_and_key():
    seen = []

    def handler(request):
        seen.append((str(request.url), request.headers.get("Authorization")))
        return message_response(content="{}")

    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    common = {"llm_model": "m", "groq_api_key": SecretStr("test-key"), "ollama_url": "http://ollama.test/v1"}
    for provider in ("groq", "ollama"):
        await make_llm_client(settings(llm_provider=provider, **common), http).complete([], [])

    assert seen == [(f"{GROQ_URL}/chat/completions", "Bearer test-key"),
                    ("http://ollama.test/v1/chat/completions", None)]


@pytest.mark.parametrize("values, missing", [({"llm_model": ""}, "LLM_MODEL"),
                                             ({"llm_model": "m", "groq_api_key": ""}, "GROQ_API_KEY")])
def test_incomplete_settings_name_what_is_missing(values, missing):
    with pytest.raises(ValueError, match=missing):
        make_llm_client(settings(llm_provider="groq", **values), httpx.AsyncClient())


def test_api_key_is_hidden_when_settings_are_printed():
    assert "test-key" not in repr(settings(groq_api_key="test-key"))


def test_prompt_asks_for_the_format_the_validator_expects():
    """An older copy of the prompt without angles would make every quip fall back to a template."""
    example = parse_answer(SYSTEM_PROMPT)
    assert example.quips and all(q.angle.startswith(("award:", "stat:")) for q in example.quips)
    assert f"at most {MAX_QUIP_LENGTH} characters" in SYSTEM_PROMPT
    assert f"at most {MAX_HEADLINE_LENGTH} characters" in SYSTEM_PROMPT
    assert "placeholder" not in SYSTEM_PROMPT.lower()


def test_agent_gets_the_same_prompt_with_tools_instead_of_facts():
    assert "## Facts\n" in SYSTEM_PROMPT and "player_stats" not in SYSTEM_PROMPT
    assert "## Facts\n" not in AGENT_PROMPT and "`player_stats`" in AGENT_PROMPT
    assert SYSTEM_PROMPT.split("## Writing")[1] == AGENT_PROMPT.split("## Writing")[1]
