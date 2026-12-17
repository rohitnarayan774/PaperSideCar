"""
generate.py — LLM client for llama.cpp server

WHAT THIS DOES:
    Sends prompts to a llama.cpp server and streams back the
    response token by token. The server can run on the same
    machine or on a separate device (tablet, second laptop, etc.)
    over your local network.

THE SIDECAR IDEA:
    This is the core of the "sidecar" concept — your main machine
    handles search and embeddings, while the LLM runs on a
    secondary device. They talk over HTTP on your local Wi-Fi.

HOW:
    llama.cpp exposes a /completion endpoint that accepts a prompt
    and streams tokens back. We send a POST request and read the
    response line by line as tokens arrive.
"""

import json
import requests


def generate(api_url: str, prompt: str,
             max_tokens: int = 1024,
             temperature: float = 0.1,
             stop: list[str] = None,
             repeat_penalty: float = 1.1) -> str:
    """
    Send a prompt to the llama.cpp server and get a response.

    Parameters:
        api_url:        base URL like "http://192.168.1.10:8080"
        prompt:         the full prompt to send
        max_tokens:     maximum response length (default 1024)
        temperature:    randomness (0.0 = deterministic, default 0.1)
        stop:           list of stop strings to end generation
        repeat_penalty: penalty for repeating tokens (default 1.1)

    Returns:
        The generated text as a string
    """
    if stop is None:
        stop = ["</s>", "Question:", "\nQuestion:", "Answer:", "\nAnswer:"]

    endpoint = f"{api_url.rstrip('/')}/completion"

    payload = {
        "prompt": prompt,
        "n_predict": max_tokens,
        "temperature": temperature,
        "stop": stop,
        "repeat_penalty": repeat_penalty,
        "stream": True,
    }

    try:
        response = requests.post(
            endpoint,
            json=payload,
            stream=True,
            timeout=120
        )
        response.raise_for_status()
    except requests.ConnectionError:
        return (
            "[ERROR] Cannot connect to LLM server at "
            f"{api_url}. Is it running?"
        )
    except requests.Timeout:
        return "[ERROR] LLM server timed out."

    # Stream and collect tokens
    full_text = ""
    for line in response.iter_lines():
        if not line:
            continue

        line = line.decode("utf-8")

        # llama.cpp sends "data: {json}" lines
        if line.startswith("data: "):
            try:
                data = json.loads(line[6:])
                token = data.get("content", "")
                full_text += token
                print(token, end="", flush=True)

                # Check if generation is done
                if data.get("stop", False):
                    break
            except json.JSONDecodeError:
                continue

    print()  # newline after streaming
    return full_text.strip()


def stream_from_llm(api_url: str, prompt: str,
                    max_tokens: int = 1024,
                    temperature: float = 0.1,
                    stop: list[str] = None,
                    repeat_penalty: float = 1.1):
    """
    Generator version — yields tokens one at a time.

    Use this with Gradio or other UIs that want streaming.

    Usage:
        for token in stream_from_llm(url, prompt):
            print(token, end="")
    """
    if stop is None:
        stop = ["</s>", "Question:", "\nQuestion:", "Answer:", "\nAnswer:"]

    endpoint = f"{api_url.rstrip('/')}/completion"

    payload = {
        "prompt": prompt,
        "n_predict": max_tokens,
        "temperature": temperature,
        "stop": stop,
        "repeat_penalty": repeat_penalty,
        "stream": True,
    }

    try:
        response = requests.post(
            endpoint,
            json=payload,
            stream=True,
            timeout=120
        )
        response.raise_for_status()
    except requests.ConnectionError:
        yield f"[ERROR] Cannot connect to LLM server at {api_url}"
        return
    except requests.Timeout:
        yield "[ERROR] LLM server timed out."
        return

    for line in response.iter_lines():
        if not line:
            continue

        line = line.decode("utf-8")
        if line.startswith("data: "):
            try:
                data = json.loads(line[6:])
                token = data.get("content", "")
                if token:
                    yield token
                if data.get("stop", False):
                    break
            except json.JSONDecodeError:
                continue
