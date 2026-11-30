"""
Pluggable VLM backend for the refinement pipeline stages.

WHY THIS EXISTS
---------------
The three refinement stages (filter, overlap resolution, gap filling) were
hardcoded to Gemini. Our VLM-only benchmark shows Gemini is the *weakest* of the
three models at tracing region outlines, which invites the obvious reviewer
question: why build the refinement stage on it?

Note the two tasks are not the same. The VLM-only benchmark asks the model to
trace polygon geometry; the refinement stages never emit masks at all -- they
read rendered overlays and return structured decisions (which detections to
drop, which overlapping claim wins, which gap belongs to which region). Skill at
one does not imply skill at the other, which is precisely why the choice has to
be settled empirically rather than argued.

This module makes the backend swappable so the same pipeline can be run
end-to-end under each model and compared.

USAGE
-----
Select with the PIPE_VLM environment variable: "gemini" (default), "claude",
"gpt". The driver propagates its environment to the stage subprocesses, so

    PIPE_VLM=claude python run_full_pipeline_batch.py --limit 98 ...

switches all four call sites at once.

FAIRNESS NOTES
--------------
* The Gemini path is byte-identical to the original hardcoded call (same model,
  same generation_config, same call shape), so the existing Gemini pipeline run
  remains valid and comparable without being re-run.
* Each backend is given the JSON-output affordance native to its API: Gemini
  `response_mime_type=application/json`, GPT `response_format=json_object`,
  Claude prompt-driven JSON plus outermost-object extraction (it has no
  equivalent flag on this endpoint and sometimes prefixes prose, which would
  otherwise be scored as a parse failure and unfairly handicap it).
* `temperature=0` is sent only to Gemini; Opus 4.8 rejects sampling parameters
  with a 400, and GPT-5.6-sol is a reasoning model that does not take it either.
"""

import io
import os
import base64

import numpy as np
from PIL import Image

# Keys live in two places: the Gemini key in Extraction_v3/.env, the Foundry and
# Azure keys in the repo-root .env. Stage subprocesses only load the former, so
# load both here or non-Gemini providers fail with a missing-key error.
try:
    from dotenv import load_dotenv
    load_dotenv("/home/railohail/VLM_Extraction_Example/.env", override=False)
    load_dotenv("/home/railohail/VLM_Extraction_Example/Extraction_v3/.env", override=False)
except ImportError:
    pass

DEFAULT_PROVIDER = "gemini"

GEMINI_MODEL = "gemini-3.1-pro-preview"
FOUNDRY_ENDPOINT = "https://ncu-ai.services.ai.azure.com/anthropic/"
FOUNDRY_MODEL = "claude-opus-4-8"
FABLE_ENDPOINT = "https://panda-mrx7iixq-eastus2.services.ai.azure.com/anthropic/"
FABLE_MODEL = "claude-fable-5"
AZURE_ENDPOINT = "https://railohail-2.openai.azure.com/"
AZURE_DEPLOYMENT = "gpt-5.6-sol"
AZURE_API_VERSION = "2024-12-01-preview"

MAX_TOKENS = 16000


def _to_pil(part):
    if isinstance(part, np.ndarray):
        return Image.fromarray(part)
    return part


def _png_b64(img):
    buf = io.BytesIO()
    _to_pil(img).save(buf, format="PNG")
    return base64.standard_b64encode(buf.getvalue()).decode("ascii")


def extract_json_object(text):
    """Return the outermost {...} block, tolerating prose or fences around it.

    Gemini and GPT are asked for JSON at the API level and need no help; Claude
    occasionally wraps its JSON in an explanatory sentence. Without this the
    stage parser sees a parse failure and the whole image degrades, which would
    penalise the model for formatting rather than reasoning.
    """
    if not text:
        return text
    s = text.strip()
    if s.startswith("```"):
        lines = [ln for ln in s.split("\n") if not ln.strip().startswith("```")]
        s = "\n".join(lines).strip()
    start = s.find("{")
    end = s.rfind("}")
    if start != -1 and end != -1 and end > start:
        return s[start:end + 1]
    return s


class _Gemini:
    """Byte-identical to the original hardcoded call path."""
    name = "gemini"
    model_id = GEMINI_MODEL
    # API_KEY's project ran out of credit in 2026-11; GEMINI_API is the live key
    key_vars = ("GEMINI_API", "API_KEY", "GOOGLE_API_KEY")

    def __init__(self):
        api_key = next((os.environ[k] for k in self.key_vars if os.environ.get(k)), None)
        if not api_key or "YOUR_API_KEY" in api_key:
            raise ValueError(f"Missing {self.key_vars[0]} for {self.model_id}")
        import google.generativeai as genai
        genai.configure(api_key=api_key)
        self._m = genai.GenerativeModel(
            self.model_id,
            generation_config={"temperature": 0, "response_mime_type": "application/json"},
        )

    def generate(self, parts):
        resp = self._m.generate_content([_to_pil(p) for p in parts])
        return resp.text or ""


class _Argon(_Gemini):
    """Gemini 4 Argon, same API and call shape as the paper's Gemini path."""
    name = "argon"
    model_id = "gemini-4-argon"
    key_vars = ("GEMINI_API", "GEMINI_API_KEY")


class _Claude:
    """Anthropic Foundry backend. Subclassed for Fable 5, which is served from a
    different deployment with its own key."""
    name = "claude"
    model_id = FOUNDRY_MODEL
    endpoint = FOUNDRY_ENDPOINT
    key_var = "FOUNDRY_API_KEY"

    def __init__(self):
        api_key = os.environ.get(self.key_var)
        if not api_key or "YOUR_API_KEY" in api_key:
            raise ValueError(f"Missing {self.key_var} for {self.model_id}")
        from anthropic import AnthropicFoundry
        self._c = AnthropicFoundry(api_key=api_key, base_url=self.endpoint, timeout=600.0)

    def generate(self, parts):
        content = []
        for p in parts:
            if isinstance(p, str):
                content.append({"type": "text", "text": p})
            else:
                content.append({"type": "image", "source": {
                    "type": "base64", "media_type": "image/png", "data": _png_b64(p)}})
        content.append({"type": "text",
                        "text": "Respond with the JSON object only, no commentary."})
        with self._c.messages.stream(
            model=self.model_id,
            max_tokens=MAX_TOKENS,
            thinking={"type": "adaptive"},
            messages=[{"role": "user", "content": content}],
        ) as stream:
            msg = stream.get_final_message()
        # Fable 5's safety classifiers can decline with HTTP 200 + empty content.
        # Return empty JSON so the stage parser degrades gracefully instead of
        # raising, and the refusal is visible in the stage log.
        if msg.stop_reason == "refusal":
            cat = getattr(getattr(msg, "stop_details", None), "category", None)
            print(f"[vlm_provider] REFUSAL from {self.model_id} (category={cat})", flush=True)
            return "{}"
        raw = "".join(b.text for b in msg.content if b.type == "text")
        return extract_json_object(raw)


class _Fable(_Claude):
    """Claude Fable 5 -- Anthropic's flagship, on its own Foundry deployment."""
    name = "fable"
    model_id = FABLE_MODEL
    endpoint = FABLE_ENDPOINT
    key_var = "FOUNDRY_FABLE_API_KEY"


class _GPT:
    name = "gpt"
    model_id = AZURE_DEPLOYMENT

    def __init__(self):
        api_key = os.environ.get("AZURE_API_KEY")
        if not api_key or "YOUR_API_KEY" in api_key:
            raise ValueError("Missing AZURE_API_KEY for GPT")
        from openai import AzureOpenAI
        self._c = AzureOpenAI(api_version=AZURE_API_VERSION,
                              azure_endpoint=AZURE_ENDPOINT, api_key=api_key)

    def generate(self, parts):
        content = []
        for p in parts:
            if isinstance(p, str):
                content.append({"type": "text", "text": p})
            else:
                content.append({"type": "image_url", "image_url": {
                    "url": "data:image/png;base64," + _png_b64(p)}})
        completion = self._c.chat.completions.create(
            model=AZURE_DEPLOYMENT,
            messages=[{"role": "user", "content": content}],
            response_format={"type": "json_object"},
            max_completion_tokens=MAX_TOKENS,
            timeout=600,
        )
        return extract_json_object(completion.choices[0].message.content or "")


# --- NCU Foundry resource (2026-09 test guide) --------------------------------
# The deployments the paper used ("claude", "fable", "gpt" above) were retired:
# their hosts no longer resolve / the key is rejected. They are kept unchanged
# as the record of what produced the paper's numbers. The backends below point
# at the replacement resource, which serves NEWER model versions (Fable 5.1, not
# Fable 5), so results from them are not interchangeable with the paper's.
NCU_ENDPOINT = "https://ncuchohsin-aifoundry.services.ai.azure.com/anthropic/"
NCU_AZURE_ENDPOINT = "https://ncuchohsin-aifoundry.cognitiveservices.azure.com/"


class _Fable51(_Claude):
    name = "fable51"
    model_id = "claude-fable-5-1"
    endpoint = NCU_ENDPOINT
    key_var = "NCU_FOUNDRY_API_KEY"


class _Opus5(_Fable51):
    name = "opus5"
    model_id = "claude-opus-5"


class _Opus55(_Fable51):
    name = "opus55"
    model_id = "claude-opus-5-5"


class _Sonnet5(_Fable51):
    name = "sonnet5"
    model_id = "claude-sonnet-5"


class _Astra:
    """GPT-6 Astra-1 on its own Foundry resource. Served through the Responses
    API on the OpenAI-compatible v1 path, so it does not share _GPT's call."""
    name = "astra"
    model_id = "gpt-6-astra-1"
    endpoint = "https://railohail-resource.services.ai.azure.com/openai/v1"

    def __init__(self):
        api_key = os.environ.get("AZURE_API_ASTRA")
        if not api_key or "YOUR_API_KEY" in api_key:
            raise ValueError("Missing AZURE_API_ASTRA for Astra")
        from openai import OpenAI
        self._c = OpenAI(base_url=self.endpoint, api_key=api_key, timeout=600.0)

    def generate(self, parts):
        content = []
        for p in parts:
            if isinstance(p, str):
                content.append({"type": "input_text", "text": p})
            else:
                content.append({"type": "input_image",
                                "image_url": "data:image/png;base64," + _png_b64(p)})
        resp = self._c.responses.create(
            model=self.model_id,
            input=[{"role": "user", "content": content}],
            text={"format": {"type": "json_object"}},
            max_output_tokens=MAX_TOKENS,
        )
        return extract_json_object(resp.output_text or "")


_REGISTRY = {"gemini": _Gemini, "claude": _Claude, "fable": _Fable, "gpt": _GPT,
             "fable51": _Fable51, "opus5": _Opus5, "opus55": _Opus55, "astra": _Astra, "argon": _Argon, "sonnet5": _Sonnet5}
_CACHE = {}


def active_provider_name():
    return (os.environ.get("PIPE_VLM") or DEFAULT_PROVIDER).strip().lower()


def get_vlm(name=None):
    """Return a cached provider selected by `name` or the PIPE_VLM env var."""
    name = (name or active_provider_name())
    if name not in _REGISTRY:
        raise ValueError(f"Unknown PIPE_VLM={name!r}; expected one of {sorted(_REGISTRY)}")
    if name not in _CACHE:
        _CACHE[name] = _REGISTRY[name]()
    return _CACHE[name]


def generate(parts, name=None, retries=4, base_delay=5.0):
    """One-shot helper: send `parts` (str | PIL.Image | ndarray) and return text.

    Retries transient transport/overload failures. The first Fable 5 pipeline run
    lost 4/98 images to `RemoteProtocolError` (dropped connection mid-stream) and
    `overloaded_error` (529) -- both retryable, but a stage that raises kills the
    whole image and shrinks the matched comparison set, so they are absorbed here
    rather than left to the caller.
    """
    import time
    vlm = get_vlm(name)
    last = None
    for attempt in range(retries):
        try:
            return vlm.generate(parts)
        except Exception as e:
            last = e
            msg = f"{type(e).__name__}: {e}"
            transient = any(k in msg for k in (
                "RemoteProtocolError", "overloaded", "Overloaded", "APIConnectionError",
                "APITimeoutError", "ReadTimeout", "IncompleteRead", "502", "503", "529",
                "429", "ResourceExhausted",
            ))
            if not transient or attempt == retries - 1:
                raise
            delay = base_delay * (2 ** attempt)
            print(f"[vlm_provider] transient failure ({msg[:120]}); "
                  f"retry {attempt + 1}/{retries - 1} in {delay:.0f}s", flush=True)
            time.sleep(delay)
    raise last
