"""
Thin wrapper around the Groq API (groq SDK, OpenAI-compatible chat completions).

- The API key comes from the GROQ_API_KEY environment variable (or .env), or is
  passed in directly (the Streamlit sidebar does this). It is never accepted
  over HTTP and never written to disk.
- Models that support strict structured outputs (openai/gpt-oss-*, qwen) get a
  JSON schema and are guaranteed to return exactly those fields. Other models
  (e.g. llama-3.3-70b-versatile) use JSON mode with the schema in the prompt.
- Rate limits: the SDK retries 429s itself, honouring Groq's retry-after header.
  If a model still fails, the next model in GROQ_FALLBACK_MODELS is tried.
"""
import json
import os

DEFAULT_MODEL = "openai/gpt-oss-120b"
DEFAULT_FALLBACK_MODELS = ["openai/gpt-oss-20b", "llama-3.3-70b-versatile"]
REQUEST_TIMEOUT_S = float(os.getenv("GROQ_TIMEOUT_S", "60"))
MAX_RETRIES = int(os.getenv("GROQ_MAX_RETRIES", "3"))
MAX_OUTPUT_TOKENS = 1024

# Models with strict JSON-schema support on Groq (constrained decoding)
STRICT_SCHEMA_PREFIXES = ("openai/gpt-oss-", "qwen/")
# Reasoning models: keep reasoning short to save tokens (free plan: ~8K tokens/min)
REASONING_PREFIXES = ("openai/gpt-oss-",)


class LLMUnavailable(RuntimeError):
    """Raised when no Groq model could produce a valid answer."""


def configured_models(preferred=None):
    """Preferred model first, then fallbacks, without duplicates."""
    first = preferred or os.getenv("GROQ_MODEL", DEFAULT_MODEL)
    env_fallbacks = os.getenv("GROQ_FALLBACK_MODELS")
    fallbacks = (
        [m.strip() for m in env_fallbacks.split(",") if m.strip()]
        if env_fallbacks else DEFAULT_FALLBACK_MODELS
    )
    models = []
    for m in [first, *fallbacks]:
        if m not in models:
            models.append(m)
    return models


def supports_strict_schema(model):
    return model.startswith(STRICT_SCHEMA_PREFIXES)


class GroqClient:

    def __init__(self, api_key=None, model=None, temperature=0.3):
        self.api_key = api_key or os.getenv("GROQ_API_KEY")
        self.models = configured_models(model)
        self.temperature = temperature
        self._client = None
        # Circuit breaker: once a failure can't be fixed by retrying (wrong key, no
        # network, unknown model), stop calling it for the rest of this run.
        self._dead_models = set()
        self._fatal_error = None

    @property
    def is_configured(self):
        return bool(self.api_key)

    def _get_client(self):
        if self._client is None:
            from groq import Groq  # imported lazily: optional dependency
            self._client = Groq(api_key=self.api_key, timeout=REQUEST_TIMEOUT_S,
                                max_retries=MAX_RETRIES)
        return self._client

    def _request_args(self, model, prompt, schema):
        args = {
            "model": model,
            "temperature": self.temperature,
            "max_tokens": MAX_OUTPUT_TOKENS,  # max_tokens: accepted by every groq SDK version (0.13 has no max_completion_tokens)
        }
        if supports_strict_schema(model):
            args["messages"] = [{"role": "user", "content": prompt}]
            args["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": schema.get("title", "result"), "strict": True, "schema": schema},
            }
        else:
            schema_text = json.dumps(schema.get("properties", {}), indent=1)
            args["messages"] = [
                {"role": "system", "content": "Reply with one JSON object only. "
                                              f"It must have exactly these fields:\n{schema_text}"},
                {"role": "user", "content": prompt},
            ]
            args["response_format"] = {"type": "json_object"}
        if model.startswith(REASONING_PREFIXES):
            # extra_body works on every groq SDK version (0.13 has no named kwargs for these)
            args["extra_body"] = {"reasoning_effort": "low", "include_reasoning": False}
        return args

    def generate_json(self, prompt, schema):
        """Returns (parsed_dict, model_used). Raises LLMUnavailable."""
        if not self.is_configured:
            raise LLMUnavailable("GROQ_API_KEY is not set")

        if self._fatal_error:
            raise LLMUnavailable(self._fatal_error)

        import groq

        client = self._get_client()
        errors = []
        for model in self.models:
            if model in self._dead_models:
                continue
            try:
                response = client.chat.completions.create(**self._request_args(model, prompt, schema))
                data = json.loads(response.choices[0].message.content)
                missing = [k for k in schema.get("required", []) if k not in data]
                if missing:
                    raise ValueError(f"missing fields {missing}")
                return data, model
            except (groq.AuthenticationError, groq.PermissionDeniedError, groq.APIConnectionError) as exc:
                # Same result for every model: give up on Groq for this run
                self._fatal_error = f"{type(exc).__name__}: {str(exc)[:200]}"
                raise LLMUnavailable(self._fatal_error) from exc
            except groq.NotFoundError as exc:
                self._dead_models.add(model)  # model removed or not available to this key
                errors.append(f"{model}: {type(exc).__name__}: {str(exc)[:200]}")
            except Exception as exc:  # rate limit after retries, bad JSON, 5xx: try next model
                errors.append(f"{model}: {type(exc).__name__}: {str(exc)[:200]}")

        raise LLMUnavailable(" | ".join(errors) or "all models unavailable")

    def list_models(self):
        """Chat models this key can use (for the dashboard's model picker)."""
        if not self.is_configured:
            return []
        skip = ("whisper", "tts", "orpheus", "guard", "safeguard")
        ids = [m.id for m in self._get_client().models.list().data]
        return sorted(i for i in ids if not any(s in i for s in skip))
