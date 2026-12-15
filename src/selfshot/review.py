"""Stream and cache structured interaction and episode reviews."""

import json
import os
import time
import urllib.error
import urllib.request
import uuid
from copy import deepcopy
from pathlib import Path
from urllib.parse import urlparse

from jsonschema import Draft202012Validator

from .storage import read, write


def endpoint():
    value = os.environ.get("SELFSHOT_RESPONSES_URL", "https://api.openai.com/v1/responses")
    parsed = urlparse(value)
    if (
        parsed.scheme != "https"
        or not parsed.hostname
        or parsed.username
        or parsed.password
        or parsed.query
        or parsed.fragment
        or not parsed.path.rstrip("/").endswith("/responses")
    ):
        raise ValueError(
            "SELFSHOT_RESPONSES_URL must end in /responses and use HTTPS without credentials, query or fragment"
        )
    return value


def _obj(props):
    return {"type": "object", "additionalProperties": False, "properties": props, "required": list(props)}


def _read_stream(reply):
    """Server-sent events of the Responses API; returns the completed response object."""
    response = None
    for raw in reply:
        line = raw.decode("utf-8", "replace").strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            break
        event = json.loads(data)
        kind = event.get("type", "")
        if kind == "response.completed":
            response = event["response"]
        elif kind in ("response.failed", "response.incomplete", "error"):
            raise ValueError(f"Responses stream ended with {kind}")
    if response is None:
        raise ValueError("stream ended without response.completed")
    return response


def _archive(path, payload, response, result, seconds, error):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("a", encoding="utf-8") as stream:
        stream.write(
            json.dumps(
                {
                    "time": time.time(),
                    "seconds": round(seconds, 1),
                    "error": error,
                    "request": _scrub(payload),
                    "response": {"status": response.get("status"), "usage": response.get("usage")}
                    if response
                    else None,
                    "result": result,
                },
                ensure_ascii=False,
            )
            + "\n"
        )


def schema_errors(value, schema):
    return [
        {
            "path": list(e.absolute_path),
            "validator": e.validator,
            "schema_constraint": {e.validator: deepcopy(e.validator_value)},
            "message": e.message[:1000],
        }
        for e in Draft202012Validator(schema).iter_errors(value)
    ]


def call_tool(
    *, instructions, content, tool_name, schema, model, effort, log_path, attempts=1, previous_result=None
):
    """Keep complete source evidence and original schemas on every correction call.

    Only a fully received response with a known schema violation can be corrected.
    Networking/incomplete-response failures propagate immediately, without replay.
    A correction is an additional, separately logged model call, never a free retry.
    """
    payload = {
        "model": model,
        "instructions": instructions,
        "store": False,
        "input": [{"role": "user", "content": content}],
        "tools": [
            {
                "type": "function",
                "name": tool_name,
                "strict": True,
                "description": "Report the result.",
                "parameters": schema,
            }
        ],
        "tool_choice": {"type": "function", "name": tool_name},
        "parallel_tool_calls": False,
        "reasoning": {"effort": effort, "summary": "auto"},
        "stream": True,
    }
    previous = previous_result
    errors = schema_errors(previous, schema) if previous is not None else []
    if previous is not None and not errors:
        raise ValueError("Correction requires an explicitly schema-invalid completed result")
    for attempt in range(max(1, min(3, attempts))):
        current = deepcopy(payload)
        if previous is not None:
            feedback = {
                "source": "STRUCTURED_OUTPUT_VALIDATION",
                "previous_completed_result": previous,
                "schema_errors": errors,
                "instruction": "Correct only the indicated output-schema violations using the unchanged source evidence "
                "and tool schema. Preserve the substantive claims, uncertainty, and candidate order. "
                "Keep valid fields unchanged. For excess evidence citations choose the permitted number "
                "of supplied frames that best establish the same before/after claim; never invent frames "
                "or omit the original uncertainty. Independent evidence review still follows.",
            }
            current["input"].append(
                {"role": "user", "content": [{"type": "input_text", "text": json.dumps(feedback)}]}
            )
        request = urllib.request.Request(
            endpoint(),
            data=json.dumps(current).encode(),
            headers={
                "Content-Type": "application/json",
                "Accept": "text/event-stream",
                "X-Client-Request-Id": "self-shot-" + uuid.uuid4().hex,
                "Authorization": "Bearer " + os.environ["OPENAI_API_KEY"],
            },
        )
        started = time.time()
        response = None
        result = None
        try:
            with urllib.request.urlopen(
                request, timeout=float(os.environ.get("SELFSHOT_TIMEOUT", "900"))
            ) as reply:
                response = _read_stream(reply)
            calls = [x for x in response.get("output", []) if x.get("type") == "function_call"]
            if len(calls) != 1 or calls[0]["name"] != tool_name:
                raise ValueError("Expected exactly the original review tool")
            result = json.loads(calls[0]["arguments"])
            errors = schema_errors(result, schema)
        except Exception as exc:
            # Error bodies and headers may echo private provider or request data.
            message = type(exc).__name__
            if isinstance(exc, urllib.error.HTTPError):
                message = f"HTTP {exc.code}"
            _archive(log_path, current, response, result, time.time() - started, message)
            raise RuntimeError(f"Reviewer failed ({message})") from None
        _archive(
            log_path,
            current,
            response,
            result,
            time.time() - started,
            json.dumps({"schema_errors": errors}) if errors else None,
        )
        if not errors:
            return result, response["usage"]
        previous = result
    raise ValueError("Completed review response still violates original schema: " + json.dumps(errors))


def _model():
    return os.environ.get("SELFSHOT_MODEL", "gpt-6.2-astra"), os.environ.get("SELFSHOT_EFFORT", "medium")


ATTEMPTS = 3  # framework review default: one send plus at most two separately logged schema corrections


def _scrub(value):
    if isinstance(value, dict):
        return {k: ("<image omitted>" if k == "image_url" else _scrub(v)) for k, v in value.items()}
    if isinstance(value, list):
        return [_scrub(v) for v in value]
    return value


def _completed_invalid(log_path, kwargs):
    """(last completed schema-invalid result, sends used) for an interrupted call; result is None
    unless the latest logged send was fully received for this same request."""
    if not Path(log_path).exists():
        return None, 0
    with Path(log_path).open() as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    if not rows:
        return None, 0
    first, last = rows[0]["request"], rows[-1]
    same = (
        first.get("instructions") == kwargs["instructions"]
        and first["input"][0]["content"] == _scrub(kwargs["content"])
        and first["tools"][0]["parameters"] == kwargs["schema"]
    )
    completed = (last.get("response") or {}).get("status") == "completed" and last.get("result") is not None
    if not (same and completed and schema_errors(last["result"], kwargs["schema"])):
        return None, len(rows)
    return last["result"], len(rows)


def _length_limits(schema):
    """Stated up front: most replies overran a limit, and each correction sends every image again."""
    found = {}

    def walk(node, name=None):
        if isinstance(node, dict):
            if "maxLength" in node and name:
                found[name] = node["maxLength"]
            for key, value in node.get("properties", {}).items():
                walk(value, key)
            if "items" in node:
                walk(node["items"], name)

    walk(schema)
    return (
        " Stay within these lengths in characters: "
        + ", ".join(f"{k} {v}" for k, v in sorted(found.items()))
        + "."
        if found
        else ""
    )


def _call(directory, name, **kwargs):
    """Cached call. A completed but schema-invalid reply is corrected by separately logged calls
    (also after an interruption); a send with unknown outcome is audited, never replayed."""
    kwargs["instructions"] += _length_limits(kwargs.get("schema") or {})
    path = Path(directory) / f"{name}.json"
    if path.exists():
        return read(path)["result"]
    if not os.environ.get("OPENAI_API_KEY"):
        raise ValueError("The reviewer needs model access via the process environment")
    endpoint()
    marker, log = Path(directory) / f"{name}.started", Path(directory) / f"{name}.log"
    if marker.exists():
        previous, used = _completed_invalid(log, kwargs)
        if previous is None or used >= ATTEMPTS:
            raise RuntimeError(
                f"{name}: earlier send has unknown outcome or exhausted corrections; audit first"
            )
        model, effort = _model()
        result, usage = call_tool(
            model=model,
            effort=effort,
            log_path=log,
            attempts=ATTEMPTS - used,
            previous_result=previous,
            **kwargs,
        )
    else:
        marker.write_text("started")
        model, effort = _model()
        result, usage = call_tool(model=model, effort=effort, log_path=log, attempts=ATTEMPTS, **kwargs)
    write(path, {"result": result, "usage": usage})
    return result
