"""Minimal client for the Ollama HTTP API."""

import json
import urllib.error
import urllib.request
from typing import Any


class OllamaError(Exception):
    """Ollama is unreachable or answered with an error."""


def _request(url: str, path: str, body: dict[str, Any] | None, timeout: float) -> Any:
    """Send a request to Ollama and decode the JSON response.

    Args:
        url: Base URL of the Ollama server.
        path: API path, e.g. `/api/tags`.
        body: JSON body for a POST request; None sends a GET request.
        timeout: Socket timeout in seconds.

    Returns:
        The decoded JSON response.

    Raises:
        OllamaError: On connection problems, HTTP errors or invalid JSON.
    """
    data = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(
        url.rstrip("/") + path,
        data=data,
        headers={"Content-Type": "application/json"} if data else {},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.load(response)
    except urllib.error.HTTPError as error:
        detail = error.read().decode(errors="replace").strip()
        raise OllamaError(f"Ollama returned HTTP {error.code}: {detail}") from error
    except urllib.error.URLError as error:
        raise OllamaError(f"cannot reach Ollama at {url}: {error.reason}") from error
    except (TimeoutError, json.JSONDecodeError) as error:
        raise OllamaError(f"no valid response from Ollama at {url}: {error}") from error


def list_models(url: str, timeout: float = 10) -> list[str]:
    """List the models installed on an Ollama server.

    Args:
        url: Base URL of the Ollama server.
        timeout: Socket timeout in seconds.

    Returns:
        Model names, sorted.

    Raises:
        OllamaError: If the server is unreachable or the response is malformed.
    """
    response = _request(url, "/api/tags", None, timeout)
    try:
        return sorted(str(model["name"]) for model in response["models"])
    except (KeyError, TypeError) as error:
        raise OllamaError(f"unexpected response from {url}/api/tags") from error


def chat(
    url: str,
    model: str,
    messages: list[dict[str, str]],
    response_format: dict[str, Any] | None = None,
    temperature: float = 0.2,
    timeout: float = 900,
) -> str:
    """Send a non-streaming chat request and return the reply text.

    Args:
        url: Base URL of the Ollama server.
        model: Model name.
        messages: Chat messages with `role` and `content`.
        response_format: JSON schema the reply must follow (Ollama structured outputs).
        temperature: Sampling temperature; low values keep translations literal.
        timeout: Socket timeout in seconds; generous because large models can be slow.

    Returns:
        The content of the reply message.

    Raises:
        OllamaError: On connection problems, HTTP errors or an unexpected response.
    """
    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "stream": False,
        "options": {"temperature": temperature},
    }
    if response_format is not None:
        body["format"] = response_format
    response = _request(url, "/api/chat", body, timeout)
    try:
        return str(response["message"]["content"])
    except (KeyError, TypeError) as error:
        raise OllamaError(f"unexpected response from {url}/api/chat") from error
