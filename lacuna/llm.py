import contextlib
import json
import re
import threading
import time

import requests

from .config import API_KEY, AZURE_ENDPOINT, MAIN_MODEL, MAX_RETRIES, REQUEST_TIMEOUT, is_reasoning_model


class LLMError(Exception):
    pass


_tl = threading.local()


@contextlib.contextmanager
def english_only():
    """Calls inside this block ignore the client's output language. Used for
    anything that becomes a search query: arXiv and OpenAlex index English."""
    _tl.depth = getattr(_tl, "depth", 0) + 1
    try:
        yield
    finally:
        _tl.depth -= 1


def language_note(language: str | None) -> str:
    if not language or language.strip().lower() in ("english", "en"):
        return ""
    return (
        f"\n\nOUTPUT LANGUAGE: the user writes in {language}. Write every free-text value "
        f"(summaries, explanations, verdicts, proposal prose) in {language}. Keep JSON keys, "
        "enum labels (such as Low/Medium/High, PASS/FAIL, already_published) and paper titles "
        "exactly as they are, in English."
    )


class LLMClient:
    """Chat-completions client for an Azure AI Foundry / OpenAI-compatible endpoint."""

    # Set False the first time the endpoint rejects stream_options, so later
    # streamed calls skip it (token counts then fall back to an estimate).
    _stream_usage = True

    def __init__(self, model: str | None = None, sink=None, on_usage=None):
        # Resolve the configured deployment when no override is given; an
        # explicit null model makes Azure fail with "Missed model deployment".
        self.model = model or MAIN_MODEL
        # sink(chunk: str) receives streamed tokens (reasoning included) as they
        # arrive - the UI's live feed. When set, requests use SSE streaming.
        self.sink = sink
        # on_usage(tokens_in, tokens_out) is called once per completed request;
        # the pipeline uses it to attribute spend to the run's owner.
        self.on_usage = on_usage
        # Language the user wrote in (set by the pipeline); free-text output
        # follows it, search queries stay English (see english_only).
        self.output_language: str | None = None
        self._session = requests.Session()
        if not API_KEY:
            raise LLMError(
                "LACUNA_AZURE_API_KEY is not set. Copy .env.example to .env and add your key."
            )

    def chat(
        self,
        system: str,
        user: str,
        json_mode: bool = False,
        temperature: float = 0.7,
        max_tokens: int | None = None,
    ) -> str:
        reasoning = is_reasoning_model(self.model)
        if self.output_language and not getattr(_tl, "depth", 0):
            system = system + language_note(self.output_language)
        payload: dict = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": temperature,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        if max_tokens and not reasoning:
            # Reasoning models spend completion tokens thinking; a tight cap
            # truncates before any answer text exists.
            payload["max_tokens"] = max_tokens

        last_err: Exception | None = None
        for attempt in range(1 + MAX_RETRIES):
            try:
                if self.sink is not None:
                    content = self._chat_streaming(payload)
                else:
                    resp = self._session.post(
                        AZURE_ENDPOINT,
                        headers={
                            "Content-Type": "application/json",
                            "Authorization": f"Bearer {API_KEY}",
                        },
                        json=payload,
                        timeout=REQUEST_TIMEOUT,
                    )
                    if resp.status_code != 200:
                        last_err = LLMError(f"HTTP {resp.status_code}: {resp.text[:300]}")
                        time.sleep(1.5 * (attempt + 1))
                        continue
                    body = resp.json()
                    content = body["choices"][0]["message"]["content"] or ""
                    self._report(body.get("usage"), payload, len(content))
                content = self._strip_think(content)
                return self._strip_json_fence(content) if json_mode else content
            except requests.RequestException as exc:
                last_err = exc
            except LLMError as exc:
                last_err = exc
            time.sleep(1.5 * (attempt + 1))

        raise LLMError(f"LLM request failed after retries: {last_err}")

    def _chat_streaming(self, payload: dict) -> str:
        """SSE stream: every delta (reasoning included) goes to the sink as it
        arrives, so the UI can show the model literally thinking."""
        base = payload
        payload = {**base, "stream": True}
        if LLMClient._stream_usage:
            # Ask for the final usage chunk; without it streamed calls would
            # have no token counts to attribute.
            payload["stream_options"] = {"include_usage": True}
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {API_KEY}",
            "Accept": "text/event-stream",
        }
        resp = self._session.post(AZURE_ENDPOINT, headers=headers, json=payload,
                                  timeout=REQUEST_TIMEOUT, stream=True)
        if resp.status_code == 400 and "stream_options" in payload:
            # A deployment that doesn't know stream_options: retry without it.
            resp.close()
            payload.pop("stream_options")
            resp = self._session.post(AZURE_ENDPOINT, headers=headers, json=payload,
                                      timeout=REQUEST_TIMEOUT, stream=True)
            if resp.status_code == 200:
                LLMClient._stream_usage = False
        if resp.status_code != 200:
            raise LLMError(f"HTTP {resp.status_code}: {resp.text[:300]}")
        parts: list[str] = []
        usage = None
        streamed = 0
        # text/event-stream arrives without a charset, so requests would decode
        # it as ISO-8859-1 and mangle every non-ASCII character (all of Chinese,
        # Hindi, accents, math symbols). The chat API always sends UTF-8.
        resp.encoding = "utf-8"
        try:
            for raw in resp.iter_lines(decode_unicode=True):
                if not raw or not raw.startswith("data:"):
                    continue
                data = raw[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    chunk = json.loads(data)
                except json.JSONDecodeError:
                    continue
                if isinstance(chunk, dict) and chunk.get("usage"):
                    usage = chunk["usage"]  # arrives on a final chunk with no choices
                try:
                    delta = chunk["choices"][0].get("delta", {})
                except (KeyError, IndexError, TypeError, AttributeError):
                    continue
                thinking = delta.get("reasoning_content") or ""
                answer = delta.get("content") or ""
                streamed += len(thinking) + len(answer)
                if thinking:
                    try:
                        self.sink(thinking)
                    except Exception:
                        pass
                if answer:
                    parts.append(answer)
                    try:
                        self.sink(answer)
                    except Exception:
                        pass
        finally:
            resp.close()
        self._report(usage, base, streamed)
        return "".join(parts)

    def _report(self, usage, payload: dict, out_chars: int) -> None:
        """Hand this request's token counts to on_usage. Uses the provider's
        usage block when present; otherwise estimates at ~4 characters per
        token so spend is never silently recorded as zero."""
        if self.on_usage is None:
            return
        tin = tout = 0
        if isinstance(usage, dict):
            tin = int(usage.get("prompt_tokens") or 0)
            tout = int(usage.get("completion_tokens") or 0)
            total = int(usage.get("total_tokens") or 0)
            if total > tin + tout:
                # Some providers report reasoning tokens only in the total.
                tout = total - tin
        if not tin and not tout:
            tin = sum(len(m.get("content") or "") for m in payload.get("messages", [])) // 4
            tout = max(1, out_chars // 4)
        try:
            self.on_usage(tin, tout)
        except Exception:
            pass  # accounting must never fail a completion

    @staticmethod
    def _strip_think(text: str) -> str:
        return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()

    @staticmethod
    def _strip_json_fence(text: str) -> str:
        text = text.strip()
        fence = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, re.DOTALL)
        if fence:
            return fence.group(1).strip()
        return text

    def chat_json(
        self,
        system: str,
        user: str,
        temperature: float = 0.7,
        required_keys: list[str] | None = None,
    ) -> dict | list:
        """JSON call with two self-repair rounds smaller models need:
        invalid JSON gets one retry showing the broken output, and a reply
        missing/blanking any of `required_keys` gets one retry naming them.
        """
        parsed = self._chat_json_once(system, user, temperature)
        missing = self._missing_keys(parsed, required_keys)
        if missing:
            repair = (
                f"{user}\n\nYour previous JSON reply was missing or left empty these "
                f"required keys: {', '.join(missing)}. Reply again with the COMPLETE "
                "corrected JSON containing every required key, non-empty."
            )
            try:
                retry = self._chat_json_once(system, repair, 0.2)
                if not self._missing_keys(retry, required_keys):
                    return retry
            except LLMError:
                pass  # the first parse is still the best artifact we have
        return parsed

    def _chat_json_once(self, system: str, user: str, temperature: float) -> dict | list:
        raw = self.chat(system, user, json_mode=True, temperature=temperature)
        try:
            return self._parse_json(raw)
        except LLMError:
            # One repair round: show the model its own broken output.
            repair = (
                f"{user}\n\nYour previous reply was not valid JSON. It began:\n"
                f"{raw[:500]}\n\nReply again with ONLY the corrected JSON."
            )
            raw = self.chat(system, repair, json_mode=True, temperature=0.2)
            return self._parse_json(raw)

    @staticmethod
    def _missing_keys(parsed, required_keys: list[str] | None) -> list[str]:
        if not required_keys or not isinstance(parsed, dict):
            return []
        return [k for k in required_keys if not str(parsed.get(k) or "").strip()]

    @staticmethod
    def _parse_json(raw: str) -> dict | list:
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            match = re.search(r"\{.*\}|\[.*\]", raw, re.DOTALL)
            if match:
                try:
                    parsed = json.loads(match.group(0))
                except json.JSONDecodeError:
                    raise LLMError(f"Model returned invalid JSON: {raw[:300]}") from exc
            else:
                raise LLMError(f"Model returned invalid JSON: {raw[:300]}") from exc
        if not isinstance(parsed, (dict, list)):
            raise LLMError(f"Model returned unexpected JSON shape: {type(parsed)}")
        return parsed
