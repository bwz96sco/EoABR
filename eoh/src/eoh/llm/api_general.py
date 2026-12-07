import http.client
import json
import os
import socket
import subprocess
import threading
import time
from urllib.parse import urlparse


_TRUE_VALUES = {"1", "true", "yes", "y", "on", "enabled"}
_FALSE_VALUES = {"0", "false", "no", "n", "off", "disabled"}


def _env_first(*names):
    for name in names:
        value = os.environ.get(name)
        if value is not None and value.strip() != "":
            return value.strip()
    return None


def _env_bool(*names):
    value = _env_first(*names)
    if value is None:
        return None
    normalized = value.strip().lower()
    if normalized in _TRUE_VALUES:
        return True
    if normalized in _FALSE_VALUES:
        return False
    raise ValueError(f"Expected boolean env value for {names[0]}, got {value!r}")


def _env_json(*names):
    value = _env_first(*names)
    if value is None:
        return None
    return json.loads(value)


def _env_csv(*names):
    value = _env_first(*names)
    if value is None:
        return None
    return [item.strip() for item in value.split(",") if item.strip()]


class InterfaceAPI:
    def __init__(
        self,
        api_endpoint,
        api_key,
        model_LLM,
        debug_mode,
        request_timeout_s=30,
        total_timeout_s=90,
    ):
        self.api_endpoint = api_endpoint
        self.api_key = api_key
        self.model_LLM = model_LLM
        self.debug_mode = debug_mode
        self.n_trial = 5
        self.request_timeout_s = max(1, int(request_timeout_s))
        self.total_timeout_s = max(self.request_timeout_s, int(total_timeout_s))
        self._parsed_endpoint_cache = self._parsed_endpoint()
        self._request_path_cache = self._build_request_path(self._parsed_endpoint_cache)
        self._connection = None
        self._auth_mode = self._resolve_auth_mode()
        self._access_token = None
        self._access_token_deadline = 0.0
        self.last_request_meta = {
            "status": "not_started",
            "attempts": 0,
            "elapsed_ms": 0.0,
            "error_type": None,
            "http_status": None,
            "error_excerpt": None,
            "response_model": None,
            "usage": None,
            "system_fingerprint": None,
            "openrouter_metadata": None,
            "generation_id": None,
        }

    def __getstate__(self):
        """Drop live connection state so joblib workers can unpickle safely."""
        state = self.__dict__.copy()
        state["_connection"] = None
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._connection = None

    def get_response(self, prompt_content):
        payload_explanation = json.dumps(self._build_payload(prompt_content))

        response = None
        start_time = time.monotonic()
        for attempt in range(1, self.n_trial + 1):
            elapsed_before_attempt = time.monotonic() - start_time
            if elapsed_before_attempt >= self.total_timeout_s:
                self.last_request_meta = self._request_meta(
                    status="llm_timeout",
                    attempts=attempt - 1,
                    elapsed_ms=round(elapsed_before_attempt * 1000, 3),
                    error_type="TotalTimeoutExceeded",
                    timeout=True,
                )
                return None

            attempt_start = time.monotonic()
            try:
                status, data, response_headers = self._request_with_hard_timeout(payload_explanation)
                data_text = self._decode_response_data(data)
                json_data = self._load_json_response(
                    data_text,
                    status=status,
                    attempt=attempt,
                    elapsed_ms=round((time.monotonic() - start_time) * 1000, 3),
                )
                if status >= 400:
                    self.last_request_meta = self._request_meta(
                        status="llm_error",
                        attempts=attempt,
                        elapsed_ms=round((time.monotonic() - start_time) * 1000, 3),
                        error_type="HTTPError",
                        http_status=status,
                        error_excerpt=data_text[:500],
                        response_headers=response_headers,
                        **self._response_meta_fields(json_data, response_headers),
                    )
                    if status in {401, 403}:
                        self._invalidate_access_token()
                    raise RuntimeError(
                        f"HTTP {status} from LLM API. Body: {data_text[:500]}"
                    )
                if "choices" not in json_data:
                    self.last_request_meta = self._request_meta(
                        status="llm_error",
                        attempts=attempt,
                        elapsed_ms=round((time.monotonic() - start_time) * 1000, 3),
                        error_type="KeyError",
                        http_status=status,
                        error_excerpt=data_text[:500],
                        response_headers=response_headers,
                        **self._response_meta_fields(json_data, response_headers),
                    )
                    raise KeyError(
                        f"'choices' not in API response. "
                        f"Keys: {list(json_data.keys())}. "
                        f"Body: {data_text[:500]}"
                    )
                response = json_data["choices"][0]["message"]["content"]
                self.last_request_meta = self._request_meta(
                    status="success",
                    attempts=attempt,
                    elapsed_ms=round((time.monotonic() - start_time) * 1000, 3),
                    error_type=None,
                    http_status=status,
                    response_headers=response_headers,
                    **self._response_meta_fields(json_data, response_headers),
                )
                break
            except Exception as e:
                self._reset_connection()
                error_type = type(e).__name__
                is_timeout = isinstance(e, (TimeoutError, socket.timeout))
                previous_meta = dict(getattr(self, "last_request_meta", {}))
                if previous_meta.get("attempts") != attempt:
                    previous_meta = {}
                self.last_request_meta = self._request_meta(
                    status="llm_timeout" if is_timeout else "llm_error",
                    attempts=attempt,
                    elapsed_ms=round((time.monotonic() - start_time) * 1000, 3),
                    error_type=error_type,
                    timeout=is_timeout,
                    **{
                        key: value
                        for key, value in previous_meta.items()
                        if key
                        in {
                            "http_status",
                            "error_excerpt",
                            "response_model",
                            "usage",
                            "system_fingerprint",
                            "openrouter_metadata",
                            "generation_id",
                            "response_headers",
                        }
                    },
                )
                if self.debug_mode:
                    print(f"Error in API (attempt {attempt}/{self.n_trial}): {e}")
                else:
                    print(f"API error (attempt {attempt}/{self.n_trial}): {error_type}: {e}")
                if attempt < self.n_trial:
                    attempt_elapsed = time.monotonic() - attempt_start
                    if is_timeout and attempt_elapsed >= self.request_timeout_s:
                        time.sleep(0)
                    else:
                        time.sleep(min(2 ** attempt, 16))
                continue

        return response

    def _build_payload(self, prompt_content):
        payload = {
            "model": self.model_LLM,
            "stream": False,
            "messages": [
                {"role": "user", "content": prompt_content}
            ],
        }

        provider = self._build_openrouter_provider()
        if provider:
            payload["provider"] = provider

        metadata = self._build_openrouter_metadata()
        if metadata:
            payload["metadata"] = metadata

        session_id = _env_first("OPENROUTER_SESSION_ID", "LLM_SESSION_ID")
        if session_id is None and self._is_openrouter_endpoint():
            session_id = os.environ.get("ABR_RUN_ID")
        if session_id:
            payload["session_id"] = session_id

        trace_id = _env_first("OPENROUTER_TRACE_ID", "LLM_TRACE_ID")
        if trace_id:
            payload["trace_id"] = trace_id

        trace_name = _env_first("OPENROUTER_TRACE_NAME", "LLM_TRACE_NAME")
        if trace_name:
            payload["trace_name"] = trace_name

        trace = _env_json("OPENROUTER_TRACE_JSON", "LLM_TRACE_JSON")
        if isinstance(trace, dict):
            payload.update(trace)

        seed = _env_first("OPENROUTER_SEED", "LLM_SEED")
        if seed is not None:
            payload["seed"] = int(seed)

        extra_body = _env_json("OPENROUTER_EXTRA_BODY_JSON", "LLM_EXTRA_BODY_JSON")
        if isinstance(extra_body, dict):
            payload.update(extra_body)

        return payload

    def _build_openrouter_provider(self):
        provider = _env_json("OPENROUTER_PROVIDER_JSON", "LLM_PROVIDER_JSON")
        if provider is not None:
            if not isinstance(provider, dict):
                raise ValueError("OPENROUTER_PROVIDER_JSON must decode to an object")
            return provider

        provider = {}
        order = _env_csv("OPENROUTER_PROVIDER_ORDER", "LLM_PROVIDER_ORDER")
        only = _env_csv("OPENROUTER_PROVIDER_ONLY", "LLM_PROVIDER_ONLY")
        ignore = _env_csv("OPENROUTER_PROVIDER_IGNORE", "LLM_PROVIDER_IGNORE")
        if order:
            provider["order"] = order
        if only:
            provider["only"] = only
        if ignore:
            provider["ignore"] = ignore

        allow_fallbacks = _env_bool("OPENROUTER_ALLOW_FALLBACKS", "LLM_ALLOW_FALLBACKS")
        if allow_fallbacks is not None:
            provider["allow_fallbacks"] = allow_fallbacks

        require_parameters = _env_bool(
            "OPENROUTER_REQUIRE_PARAMETERS",
            "LLM_REQUIRE_PARAMETERS",
        )
        if require_parameters is not None:
            provider["require_parameters"] = require_parameters

        data_collection = _env_first("OPENROUTER_DATA_COLLECTION", "LLM_DATA_COLLECTION")
        if data_collection:
            provider["data_collection"] = data_collection

        sort = _env_first("OPENROUTER_PROVIDER_SORT", "LLM_PROVIDER_SORT")
        if sort:
            provider["sort"] = sort

        return provider

    def _build_openrouter_metadata(self):
        metadata = _env_json("OPENROUTER_METADATA_JSON", "LLM_METADATA_JSON")
        if metadata is not None:
            if not isinstance(metadata, dict):
                raise ValueError("OPENROUTER_METADATA_JSON must decode to an object")
            return metadata

        if not self._is_openrouter_endpoint():
            return None

        metadata = {
            "project": "EoABR",
        }
        env_map = {
            "run_id": "ABR_RUN_ID",
            "campaign": "ABR_CAMPAIGN",
            "dataset": "DATASET",
            "eoh_dataset": "ABR_EOH_DATASET",
            "output_name": "ABR_OUTPUT_NAME",
        }
        for key, env_name in env_map.items():
            value = os.environ.get(env_name)
            if value:
                metadata[key] = value

        return metadata if len(metadata) > 1 else None

    def _request_meta(self, **kwargs):
        meta = {
            "status": kwargs.pop("status"),
            "attempts": kwargs.pop("attempts"),
            "elapsed_ms": kwargs.pop("elapsed_ms"),
            "error_type": kwargs.pop("error_type", None),
            "retry_count": max(0, kwargs.get("attempts", 0) - 1),
            "timeout": kwargs.pop("timeout", False),
            "http_status": None,
            "error_excerpt": None,
            "response_model": None,
            "usage": None,
            "system_fingerprint": None,
            "openrouter_metadata": None,
            "generation_id": None,
        }
        meta.update(kwargs)
        meta["retry_count"] = max(0, int(meta.get("attempts") or 0) - 1)
        return meta

    def _decode_response_data(self, data):
        if isinstance(data, bytes):
            return data.decode("utf-8", errors="replace")
        return str(data)

    def _load_json_response(self, data_text, *, status, attempt, elapsed_ms):
        try:
            parsed = json.loads(data_text)
        except json.JSONDecodeError as exc:
            self.last_request_meta = self._request_meta(
                status="llm_error",
                attempts=attempt,
                elapsed_ms=elapsed_ms,
                error_type="JSONDecodeError",
                http_status=status,
                error_excerpt=data_text[:500],
            )
            raise ValueError(
                f"Invalid JSON response from LLM API. Body: {data_text[:500]}"
            ) from exc
        if not isinstance(parsed, dict):
            raise ValueError("Expected JSON object response from LLM API")
        return parsed

    def _response_meta_fields(self, json_data, response_headers):
        headers = {str(k).lower(): v for k, v in (response_headers or {}).items()}
        return {
            "response_model": json_data.get("model"),
            "usage": json_data.get("usage"),
            "system_fingerprint": json_data.get("system_fingerprint"),
            "openrouter_metadata": json_data.get("openrouter_metadata"),
            "generation_id": json_data.get("id") or headers.get("x-generation-id"),
        }

    def _request_with_hard_timeout(self, payload):
        """Execute HTTP request with a hard wall-clock timeout via threading.

        The socket-level timeout on http.client can be defeated by servers that
        send data in small chunks (e.g. Vertex AI with thinking models).  This
        method enforces request_timeout_s as a true wall-clock deadline.
        """
        result = {}

        def _do_request():
            try:
                conn = self._get_connection()
                headers = self._build_headers()
                conn.request("POST", self._request_path_cache, payload, headers)
                res = conn.getresponse()
                data = res.read()
                result["status"] = res.status
                result["data"] = data
                result["headers"] = dict(res.getheaders())
            except Exception as exc:
                result["error"] = exc

        t = threading.Thread(target=_do_request, daemon=True)
        t.start()
        t.join(timeout=self.request_timeout_s)

        if t.is_alive():
            # Thread still running — force-close the connection to unblock it
            self._reset_connection()
            raise TimeoutError(
                f"Hard timeout after {self.request_timeout_s}s (server still processing)"
            )

        if "error" in result:
            raise result["error"]

        return result["status"], result["data"], result.get("headers", {})

    def _parsed_endpoint(self):
        endpoint = self.api_endpoint.strip()
        if "://" not in endpoint:
            endpoint = f"https://{endpoint}"
        return urlparse(endpoint)

    def _get_connection(self):
        if self._connection is None:
            self._connection = self._make_connection()
        return self._connection

    def _reset_connection(self):
        if self._connection is None:
            return
        try:
            self._connection.close()
        except Exception:
            pass
        self._connection = None

    def _make_connection(self):
        parsed = self._parsed_endpoint_cache
        host = parsed.netloc or parsed.path
        if parsed.scheme == "http":
            return http.client.HTTPConnection(host, timeout=self.request_timeout_s)
        return http.client.HTTPSConnection(host, timeout=self.request_timeout_s)

    def _request_path(self):
        return self._request_path_cache

    def _resolve_auth_mode(self):
        mode = os.environ.get("LLM_API_AUTH_MODE", "").strip().lower()
        if mode:
            return mode

        api_key = (self.api_key or "").strip().lower()
        if api_key in {"gcloud-adc", "vertex-adc", "adc", "gcp-adc"}:
            return "gcloud-adc"

        return "static"

    def _build_headers(self):
        headers = {
            "Authorization": "Bearer " + self._resolve_bearer_token(),
            "User-Agent": "Apifox/1.0.0 (https://apifox.com)",
            "Content-Type": "application/json",
            "Connection": "keep-alive",
            "x-api2d-no-cache": "1",
        }

        referer = _env_first("OPENROUTER_HTTP_REFERER", "OPENROUTER_HTTP_REFERRER")
        if referer:
            headers["HTTP-Referer"] = referer

        title = _env_first("OPENROUTER_TITLE", "OPENROUTER_X_TITLE", "LLM_APP_TITLE")
        if title:
            headers["X-OpenRouter-Title"] = title
        elif self._is_openrouter_endpoint():
            headers["X-OpenRouter-Title"] = "EoABR"

        metadata_header = _env_first("OPENROUTER_EXPERIMENTAL_METADATA")
        if metadata_header:
            headers["X-OpenRouter-Experimental-Metadata"] = metadata_header
        else:
            enable_metadata = _env_bool("OPENROUTER_ENABLE_METADATA")
            if enable_metadata or (enable_metadata is None and self._is_openrouter_endpoint()):
                headers["X-OpenRouter-Experimental-Metadata"] = "enabled"

        extra_headers = _env_json("OPENROUTER_EXTRA_HEADERS_JSON", "LLM_EXTRA_HEADERS_JSON")
        if isinstance(extra_headers, dict):
            for key, value in extra_headers.items():
                headers[str(key)] = str(value)

        return headers

    def _is_openrouter_endpoint(self):
        host = (self._parsed_endpoint_cache.netloc or self._parsed_endpoint_cache.path).lower()
        return "openrouter.ai" in host

    def _resolve_bearer_token(self):
        if self._auth_mode != "gcloud-adc":
            return self.api_key

        now = time.monotonic()
        if self._access_token and now < self._access_token_deadline:
            return self._access_token

        command_timeout_s = max(5, min(self.request_timeout_s, 30))
        try:
            completed = subprocess.run(
                ["gcloud", "auth", "application-default", "print-access-token"],
                capture_output=True,
                check=False,
                text=True,
                timeout=command_timeout_s,
            )
        except Exception as exc:
            raise RuntimeError(
                f"Failed to refresh Google Cloud access token: {exc}"
            ) from exc

        token = completed.stdout.strip()
        if completed.returncode != 0 or not token:
            detail = completed.stderr.strip() or completed.stdout.strip() or "empty output"
            raise RuntimeError(
                f"Failed to refresh Google Cloud access token via gcloud ADC: {detail}"
            )

        ttl_raw = os.environ.get("LLM_GCLOUD_ACCESS_TOKEN_TTL_S", "3000")
        try:
            ttl_s = max(60, int(ttl_raw))
        except ValueError:
            ttl_s = 3000

        self._access_token = token
        self._access_token_deadline = time.monotonic() + ttl_s
        return token

    def _invalidate_access_token(self):
        if self._auth_mode != "gcloud-adc":
            return
        self._access_token = None
        self._access_token_deadline = 0.0

    def _build_request_path(self, parsed):
        base_path = parsed.path.rstrip("/")
        if not base_path:
            return "/v1/chat/completions"
        if base_path.endswith("/chat/completions"):
            return base_path
        if base_path.endswith("/openapi"):
            return f"{base_path}/chat/completions"
        if base_path.endswith("/v1"):
            return f"{base_path}/chat/completions"
        return f"{base_path}/v1/chat/completions"
