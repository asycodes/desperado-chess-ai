"""LLM commentary: a headline and one quip per player. The live service sends the facts up front (write_from_facts);
the evaluation also runs an agent that looks them up itself (write_with_tools). Every expected failure raises
AgentError, so the caller has one thing to catch before using the templates.
"""

import asyncio
import json
import logging
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

import httpx
from mcp import Client, MCPError
from pydantic import BaseModel, ValidationError

from app.commentary import angles
from app.mcp_server import MatchContext, build_server

if TYPE_CHECKING:
    from app.main import Settings   # type only: app.main imports this module


log = logging.getLogger(__name__)

GROQ_URL = "https://api.groq.com/openai/v1"
SYSTEM_PROMPT = Path(__file__).with_name("commentary_prompt.md").read_text(encoding="utf-8")
MIN_ANSWER_SECONDS = 2.0   # don't wait out a rate limit if less than this would be left for the answer

# The agent gets the same prompt, with this in place of the "Facts" section.
TOOLS_SECTION = """## Gathering facts

- Use the tools before you write anything. Start with `get_overview`, then look up each player with
  `player_stats`. Use `key_moments` when a player's worst move or a checkmate might make the better joke.
- Tool calls are limited. Ask for several in one turn when you can.
- If a tool returns an error, correct the call or leave that fact out.

Angles you can use:

- `award:<award_id>` for an award that `get_overview` gave to that player, for example `award:clock_victim`.
- `stat:<name>` for a value that `player_stats` returned for that player, for example `stat:timeouts`. A value
  that is null or 0 doesn't count.
- `stat:worst_move` or `stat:checkmate` for a moment of that kind in that player's `key_moments`.
"""
AGENT_PROMPT = re.sub(r"## Facts\n.*?(?=\n## )", lambda _: TOOLS_SECTION, SYSTEM_PROMPT, flags=re.DOTALL)

FINAL_REQUEST = ("No more tool calls. Using only the facts you already have, reply with just the JSON object: "
                 '{"headline": "...", "quips": [{"player": "P1", "angle": "stat:timeouts", "text": "..."}]}')


RETRY_REQUEST = """Your answer has these problems:
{problems}

Fix them using only the facts you were given and keep the rest as it is. Reply with the complete JSON object."""


class AgentError(Exception):
    """No usable commentary. Carries how far the run got, for the report's meta."""
    tool_calls: int = 0
    retried: bool = False


class AgentTimeout(AgentError):
    """The whole run took longer than its time limit."""


class InvalidAnswer(AgentError):
    """The model's final answer wasn't JSON in the expected shape."""


class ProviderError(AgentError):
    """The LLM provider failed or couldn't be reached. status_code is None when there was no HTTP response,
    retry_after is the wait in seconds that came with a 429, if any."""

    def __init__(self, message: str, status_code: int | None = None, retry_after: float | None = None):
        super().__init__(message)
        self.status_code = status_code
        self.retry_after = retry_after


# ---------- LLM client ----------

@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any] | None   # None when the model's arguments weren't a JSON object


@dataclass(frozen=True)
class LLMReply:
    """Either tool calls to run or, when there are none, the model's text."""
    text: str = ""
    tool_calls: tuple[ToolCall, ...] = ()
    tokens: int = 0   # prompt + completion, as reported by the provider; 0 if it doesn't say


class LLMClient(Protocol):
    async def complete(self, messages: list[dict], tools: list[dict]) -> LLMReply:
        """Messages and tools use the OpenAI chat format. With no tools, the reply should be a JSON object."""
        ...


class OpenAICompatibleClient:
    """Any provider with an OpenAI-style /chat/completions endpoint, such as Groq and Ollama."""

    def __init__(self, http: httpx.AsyncClient, base_url: str, model: str, api_key: str | None = None,
                 timeout_seconds: float = 20.0):
        self._http = http
        self._url = f"{base_url.rstrip('/')}/chat/completions"
        self._model = model
        self._headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._timeout = timeout_seconds

    async def complete(self, messages: list[dict], tools: list[dict]) -> LLMReply:
        body: dict[str, Any] = {"model": self._model, "messages": messages}
        if tools:
            body["tools"] = tools
        else:
            # Not sent together with tools: providers may reject JSON mode combined with tool calling.
            body["response_format"] = {"type": "json_object"}

        try:
            response = await self._http.post(self._url, json=body, headers=self._headers, timeout=self._timeout)
        except httpx.HTTPError as e:
            raise ProviderError(f"Could not reach the LLM provider: {type(e).__name__}") from e
        if response.status_code == 429:
            raise ProviderError("The LLM provider is rate-limiting requests (HTTP 429)", 429, _retry_after(response))
        if not response.is_success:
            raise ProviderError(f"The LLM provider answered HTTP {response.status_code}{_error_code(response)}",
                                response.status_code)

        try:
            data = response.json()
            message = data["choices"][0]["message"]
            calls = tuple(ToolCall(c["id"], c["function"]["name"], _parse_arguments(c["function"].get("arguments")))
                          for c in message.get("tool_calls") or [])
            return LLMReply(message.get("content") or "", calls, (data.get("usage") or {}).get("total_tokens") or 0)
        except (ValueError, KeyError, IndexError, TypeError, AttributeError) as e:
            raise ProviderError("The LLM provider sent a response in an unexpected format",
                                response.status_code) from e


def _retry_after(response: httpx.Response) -> float | None:
    """Seconds from the Retry-After header. Its other form, a date, is ignored."""
    value = response.headers.get("retry-after", "").strip()
    return float(value) if re.fullmatch(r"\d{1,9}(\.\d+)?", value) else None


def _error_code(response: httpx.Response) -> str:
    """The provider's short error code, such as " (tool_use_failed)". The rest of the body is left out on purpose:
    some providers echo part of the API key in it."""
    try:
        code = response.json()["error"]["code"]
    except (ValueError, KeyError, TypeError):
        return ""
    return f" ({code})" if isinstance(code, str) and re.fullmatch(r"[a-z_]{1,40}", code) else ""


def _parse_arguments(raw: str | None) -> dict[str, Any] | None:
    try:
        arguments = json.loads(raw or "{}")
    except json.JSONDecodeError:
        return None
    if arguments is None:   # some models send "null" for a tool without parameters
        return {}
    return arguments if isinstance(arguments, dict) else None


def make_llm_client(settings: "Settings", http: httpx.AsyncClient) -> LLMClient | None:
    """The client for the configured provider, or None when the LLM is turned off."""
    if settings.llm_provider == "none":
        return None
    if not settings.llm_model:
        raise ValueError(f"LLM_PROVIDER={settings.llm_provider} needs LLM_MODEL")
    if settings.llm_provider == "groq":
        if not settings.groq_api_key:
            raise ValueError("LLM_PROVIDER=groq needs GROQ_API_KEY")
        url, key = GROQ_URL, settings.groq_api_key.get_secret_value()
    else:
        url, key = settings.ollama_url, None
    return OpenAICompatibleClient(http, url, settings.llm_model, key, settings.llm_timeout_seconds)


# ---------- final answer ----------

class DraftQuip(BaseModel):
    player: str
    angle: str = ""   # what the joke is about. The validator rejects an empty one, which costs one line, not all.
    text: str


class DraftCommentary(BaseModel):
    """What the model wrote. Only the shape is checked here, not whether the claims are true."""
    headline: str
    quips: list[DraftQuip]


def parse_answer(text: str) -> DraftCommentary:
    """Finds the answer in the model's text, which may have prose or code fences around the JSON. The last
    match wins, because reasoning models can write drafts first."""
    decoder = json.JSONDecoder()
    answer = None
    start = text.find("{")
    while start != -1:
        try:
            value, end = decoder.raw_decode(text, start)
            answer = DraftCommentary.model_validate(value)
        except json.JSONDecodeError:
            end = start + 1
        except ValidationError:
            pass   # valid JSON, but not the answer: continue after it
        start = text.find("{", end)
    if answer is None:
        raise InvalidAnswer("The model's final answer was not JSON with a headline and quips")
    return answer


# ---------- results ----------

@dataclass(frozen=True)
class ToolResult:
    """One result from the MCP tools. For the agent, exactly what the model received, including errors."""
    tool: str
    arguments: dict[str, Any]
    result: dict[str, Any]


@dataclass(frozen=True)
class AgentResult:
    """What either way of writing returns."""
    commentary: DraftCommentary
    tool_results: list[ToolResult]
    tool_calls: int                  # calls actually run, so not those refused at the limit
    retried: bool                    # whether the model was asked to fix its first answer


# Looks for problems in an answer, given the tool results so far. str() of each problem is shown to the model.
FindProblems = Callable[[DraftCommentary, list[ToolResult]], Sequence[object]]


# ---------- facts up front ----------

async def gather_facts(ctx: MatchContext) -> list[ToolResult]:
    """The overview, and every player's stats and key moments, from the same MCP tools the agent uses."""
    async with Client(build_server(ctx)) as mcp:
        async def call(tool: str, **arguments) -> ToolResult:
            return ToolResult(tool, arguments, (await mcp.call_tool(tool, arguments)).structured_content)

        facts = [await call("get_overview")]
        for pid in ctx.stats:
            facts += [await call("player_stats", player=pid), await call("key_moments", player=pid)]
        return facts


def facts_message(facts: list[ToolResult]) -> str:
    """The user message. It leaves out what a joke can't use, such as positions, moves and zeros, to save tokens."""
    overview = next(f.result for f in facts if f.tool == "get_overview")
    players = [{**p, "angles": angles(p["player"], facts)} for p in overview["players"]]
    return f"Write the commentary for this match.\n\n{json.dumps(players, separators=(',', ':'))}"


async def write_from_facts(ctx: MatchContext, llm: LLMClient, *, find_problems: FindProblems | None = None,
                           timeout_seconds: float = 20.0) -> AgentResult:
    """Sends all facts in one request, plus one more if the answer has problems. If that second request fails, the
    first answer is returned, so its good lines are kept."""
    facts: list[ToolResult] = []
    draft: DraftCommentary | None = None
    error: AgentError | None = None
    retried = False
    try:
        async with asyncio.timeout(timeout_seconds) as limit:
            facts = await gather_facts(ctx)
            messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": facts_message(facts)}]
            text = await _ask(llm, messages, limit.when())
            try:
                draft = parse_answer(text)
                problems = find_problems(draft, facts) if find_problems else []
            except InvalidAnswer as e:
                problems = [e]
            if problems:
                retried = True
                messages += [{"role": "assistant", "content": text}, _retry_message(problems)]
                draft = parse_answer(await _ask(llm, messages, limit.when()))
    except TimeoutError:
        error = AgentTimeout(f"No commentary within {timeout_seconds:g} seconds")
    except AgentError as e:
        error = e
    if error and draft is None:
        error.tool_calls, error.retried = len(facts), retried
        raise error
    if error:
        log.warning("LLM retry failed, keeping the first answer: %s: %s", type(error).__name__, error)
    return AgentResult(draft, facts, len(facts), retried)


async def _ask(llm: LLMClient, messages: list[dict], deadline: float) -> str:
    """One request without tools. If it is rate-limited and the provider's wait fits before the deadline (event loop
    time), waits and tries once more."""
    try:
        return (await llm.complete(messages, [])).text
    except ProviderError as e:
        left = deadline - asyncio.get_running_loop().time()
        if e.status_code != 429 or e.retry_after is None or e.retry_after + MIN_ANSWER_SECONDS > left:
            raise
        log.info("LLM rate limit: waiting %g s", e.retry_after)
        await asyncio.sleep(e.retry_after)
    return (await llm.complete(messages, [])).text


def _retry_message(problems: Sequence[object]) -> dict:
    return {"role": "user", "content": RETRY_REQUEST.format(problems="\n".join(f"- {p}" for p in problems))}


# ---------- agent loop (only used by the evaluation) ----------

async def write_with_tools(ctx: MatchContext, llm: LLMClient, *, find_problems: FindProblems | None = None,
                           max_tool_calls: int = 8, timeout_seconds: float = 20.0) -> AgentResult:
    """Runs the agent on one match. If find_problems objects to the answer, the model gets one chance to fix it;
    the second answer is returned unchecked. Raises AgentError for any failure the caller should expect."""
    conversation = _Conversation(llm, list(ctx.stats), max_tool_calls)
    error: AgentError | None = None
    try:
        async with asyncio.timeout(timeout_seconds):
            async with Client(build_server(ctx)) as mcp:
                # Errors are raised after the session closes: raised inside it, its task group would wrap them
                # in an ExceptionGroup, which "except AgentError" doesn't catch.
                try:
                    draft = await conversation.run(mcp, find_problems)
                except AgentError as e:
                    error = e
    except TimeoutError:
        error = AgentTimeout(f"No commentary within {timeout_seconds:g} seconds")
    if error:
        error.tool_calls, error.retried = conversation.tool_calls, conversation.retried
        raise error
    return AgentResult(draft, conversation.received, conversation.tool_calls, conversation.retried)


class _Conversation:
    """The message history of one run, with the tool results the model has received so far."""

    def __init__(self, llm: LLMClient, players: list[str], max_tool_calls: int):
        self._llm = llm
        self._max_tool_calls = max_tool_calls
        self._messages: list[dict] = [
            {"role": "system", "content": AGENT_PROMPT},
            {"role": "user", "content": f"Write the commentary for this match. Players: {', '.join(players)}. "
                                        f"You can make at most {max_tool_calls} tool calls."},
        ]
        self.received: list[ToolResult] = []
        self.tool_calls = 0
        self.retried = False

    async def run(self, mcp: Client, find_problems: FindProblems | None) -> DraftCommentary:
        tools = [_to_openai_tool(t) for t in (await mcp.list_tools()).tools]
        draft = await self._next_answer(mcp, tools)
        problems = find_problems(draft, self.received) if find_problems else []
        if problems:
            self.retried = True
            self._messages.append(_retry_message(problems))
            draft = await self._next_answer(mcp, tools)
        return draft

    async def _next_answer(self, mcp: Client, tools: list[dict]) -> DraftCommentary:
        """Runs tool calls until the model answers or the limit is reached. The limit covers the whole run."""
        names = {t["function"]["name"] for t in tools}
        while self.tool_calls < self._max_tool_calls:
            reply = await self._llm.complete(self._messages, tools)
            if not reply.tool_calls:
                self._messages.append({"role": "assistant", "content": reply.text})
                try:
                    return parse_answer(reply.text)
                except InvalidAnswer:
                    break   # one more chance below, in JSON mode

            self._messages.append(_assistant_message(reply))
            for call in reply.tool_calls:
                # Every call needs an answer in the chat format, even those over the limit.
                if self.tool_calls < self._max_tool_calls:
                    self.tool_calls += 1
                    result = await _run_tool(mcp, call, names)
                else:
                    result = {"error": "Not run: tool call limit reached"}
                self.received.append(ToolResult(call.name, call.arguments or {}, result))
                self._messages.append({"role": "tool", "tool_call_id": call.id, "content": json.dumps(result)})

        self._messages.append({"role": "user", "content": FINAL_REQUEST})
        reply = await self._llm.complete(self._messages, [])
        self._messages.append({"role": "assistant", "content": reply.text})
        return parse_answer(reply.text)


async def _run_tool(mcp: Client, call: ToolCall, names: set[str]) -> dict[str, Any]:
    """Runs one call through MCP. Mistakes by the model come back as error results, so it can correct them."""
    if call.name not in names:
        return {"error": "Unknown tool", "valid_tools": sorted(names)}
    if call.arguments is None:
        return {"error": "Tool arguments must be a JSON object"}
    try:
        result = await mcp.call_tool(call.name, call.arguments)
    except MCPError as e:
        return {"error": str(e)}
    if result.is_error or result.structured_content is None:
        return {"error": " ".join(c.text for c in result.content if c.type == "text") or "The tool failed"}
    return result.structured_content


def _to_openai_tool(tool) -> dict:
    return {"type": "function", "function": {"name": tool.name, "description": tool.description or "",
                                             "parameters": tool.input_schema}}


def _assistant_message(reply: LLMReply) -> dict:
    return {"role": "assistant", "content": reply.text, "tool_calls": [
        {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": json.dumps(c.arguments or {})}}
        for c in reply.tool_calls]}
