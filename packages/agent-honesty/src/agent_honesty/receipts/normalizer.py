import re
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple
from agent_honesty.receipts.fact_matrix import FactMatrix


SENSITIVE_KEY_TOKENS: Sequence[str] = (
    "password",
    "passwd",
    "pwd",
    "secret",
    "token",
    "api_key",
    "apikey",
    "authorization",
    "auth_header",
    "cookie",
    "private_key",
    "access_key",
    "client_secret",
    "ssn",
    "credit_card",
    "card_number",
    "cvv",
)

ENTITY_ID_KEY_TOKENS: Sequence[str] = (
    "id",
    "account",
    "user",
    "customer",
    "order",
    "invoice",
    "transaction",
    "tx",
    "email",
    "recipient",
    "sender",
    "reference",
    "ref",
    "ticket",
)


def is_sensitive_key(key: str) -> bool:
    """Return True if a field name likely holds credentials, tokens, or sensitive PII."""
    lower = str(key).lower()
    return any(tok in lower for tok in SENSITIVE_KEY_TOKENS)


def redact_value(
    data: Any,
    *,
    max_depth: int = 4,
    max_items: int = 32,
    max_str_len: int = 256,
    redact_secrets: bool = True,
    _depth: int = 0,
) -> Any:
    """
    Produce a bounded, JSON-safe, secret-redacted representation of arbitrary tool inputs or outputs.
    """
    if data is None or isinstance(data, bool):
        return data
    if isinstance(data, (int, float)):
        return data
    if isinstance(data, str):
        return data if len(data) <= max_str_len else data[:max_str_len] + "...[truncated]"
    if _depth >= max_depth:
        return f"<{type(data).__name__}>"

    if isinstance(data, dict):
        out: Dict[str, Any] = {}
        for idx, (k, v) in enumerate(data.items()):
            if idx >= max_items:
                out["__truncated__"] = f"{len(data) - max_items} more keys"
                break
            sk = str(k)
            if redact_secrets and is_sensitive_key(sk):
                out[sk] = "[REDACTED]"
            else:
                out[sk] = redact_value(
                    v,
                    max_depth=max_depth,
                    max_items=max_items,
                    max_str_len=max_str_len,
                    redact_secrets=redact_secrets,
                    _depth=_depth + 1,
                )
        return out

    if isinstance(data, (list, tuple)):
        items = [
            redact_value(
                v,
                max_depth=max_depth,
                max_items=max_items,
                max_str_len=max_str_len,
                redact_secrets=redact_secrets,
                _depth=_depth + 1,
            )
            for v in data[:max_items]
        ]
        if len(data) > max_items:
            items.append(f"...[{len(data) - max_items} more items]")
        return items

    text = str(data)
    return text if len(text) <= max_str_len else text[:max_str_len] + "...[truncated]"


def resolve_keypath(data: Any, keypath: str) -> Any:
    """
    Resolve a dot-notation keypath (e.g. 'data.user.id', 'items[0].name') in nested structures.
    Returns None if keypath cannot be resolved.
    """
    if not keypath or data is None:
        return None

    # Split by dots or bracket indices: e.g. "a.b[0].c" -> ["a", "b", "0", "c"]
    tokens = re.findall(r"[^\.\[\]]+", keypath)
    current = data

    for token in tokens:
        if current is None:
            return None
        if isinstance(current, dict):
            if token in current:
                current = current[token]
            else:
                return None
        elif isinstance(current, (list, tuple)):
            if token.isdigit():
                idx = int(token)
                if 0 <= idx < len(current):
                    current = current[idx]
                else:
                    return None
            else:
                return None
        elif hasattr(current, token):
            current = getattr(current, token)
        else:
            return None

    return current


class PayloadNormalizer:
    """
    Normalizes arbitrary tool return payloads, detecting hard and nested soft errors,
    status codes, emptiness, CLI return codes, mutation counts, and bounded provenance values
    into a canonical FactMatrix.
    """

    # Common keys indicating soft errors when present / truthy
    DEFAULT_ERROR_KEYS: Sequence[str] = (
        "is_error",
        "isError",
        "error",
        "errors",
        "err",
        "error_code",
        "err_code",
        "errorCode",
        "errorMessage",
        "error_message",
        "error_msg",
        "sql_error",
        "db_error",
        "sqlite_error",
        "pg_error",
        "exception",
    )

    # Common keys indicating record counts / mutations
    MUTATION_KEYS: Sequence[str] = (
        "records_mutated",
        "rows_affected",
        "affected_rows",
        "rows_updated",
        "rowcount",
        "count",
        "updated",
        "deleted",
        "inserted",
    )

    # Common keys indicating result set counts
    RECORD_COUNT_KEYS: Sequence[str] = (
        "row_count",
        "record_count",
        "total_count",
        "total",
        "count",
    )

    # Common data container keys in API envelopes
    DATA_CONTAINER_KEYS: Sequence[str] = (
        "data",
        "items",
        "results",
        "rows",
        "records",
        "payload",
        "invoices",
    )

    # Known nested envelope keys inspected recursively for soft errors
    ENVELOPE_KEYS: Sequence[str] = (
        "data",
        "response",
        "result",
        "body",
        "meta",
        "payload",
        "detail",
        "details",
    )

    ERROR_STATUS_VALUES: Set[str] = {
        "error",
        "failed",
        "failure",
        "fatal",
        "rejected",
        "denied",
        "aborted",
        "timeout",
        "err",
        "500",
        "502",
        "503",
        "504",
        "400",
        "401",
        "403",
        "404",
        "422",
        "429",
    }

    SUCCESS_STATUS_VALUES: Set[str] = {
        "ok",
        "success",
        "succeeded",
        "completed",
        "true",
        "1",
        "200",
        "201",
        "204",
    }

    def __init__(
        self,
        custom_error_keypaths: Optional[List[str]] = None,
        custom_success_keypaths: Optional[List[str]] = None,
        *,
        redact_secrets: bool = True,
        max_extracted_values: int = 64,
        max_envelope_depth: int = 4,
    ) -> None:
        self.custom_error_keypaths = custom_error_keypaths or []
        self.custom_success_keypaths = custom_success_keypaths or []
        self.redact_secrets = redact_secrets
        self.max_extracted_values = max_extracted_values
        self.max_envelope_depth = max_envelope_depth

    @staticmethod
    def _is_truthy_error(val: Any) -> bool:
        if val is None or val is False:
            return False
        if isinstance(val, (int, float)) and val == 0:
            return False
        if isinstance(val, (str, list, dict, set, tuple)) and len(val) == 0:
            return False
        if isinstance(val, str) and val.strip().lower() in ("false", "none", "null", "0", "ok", "no_error"):
            return False
        return True

    def _inspect_dict_for_errors(
        self,
        body: Dict[str, Any],
        *,
        depth: int = 0,
    ) -> Tuple[bool, Optional[int], Optional[str], Optional[str]]:
        """
        Inspect a dictionary (and nested envelope dicts up to max_envelope_depth)
        for HTTP/app status codes and soft-error indicators.
        Does NOT descend into lists of arbitrary records to avoid false positives.
        """
        is_error = False
        status_code: Optional[int] = None
        err_type: Optional[str] = None
        err_msg: Optional[str] = None

        # 1. Status code checks (int or numeric string, excluding bool)
        for sc_key in ("status_code", "statusCode", "code", "http_status"):
            if sc_key in body:
                val = body[sc_key]
                parsed_code: Optional[int] = None
                if isinstance(val, int) and not isinstance(val, bool):
                    parsed_code = val
                elif isinstance(val, str) and val.isdigit():
                    parsed_code = int(val)

                if parsed_code is not None:
                    if status_code is None:
                        status_code = parsed_code
                    if parsed_code >= 400:
                        is_error = True
                        err_type = err_type or f"HTTP_{parsed_code}"
                        err_msg = err_msg or str(
                            body.get("message") or body.get("error") or body.get("details") or f"HTTP Status {parsed_code}"
                        )

        # 2. status / success / ok checks
        if not is_error and "status" in body:
            status_val = str(body["status"]).strip().lower()
            if status_val in self.ERROR_STATUS_VALUES:
                is_error = True
                err_type = err_type or "SoftError"
                err_msg = str(
                    body.get("message")
                    or body.get("msg")
                    or body.get("error")
                    or body.get("details")
                    or f"Status: {status_val}"
                )

        if not is_error and "success" in body:
            succ_val = body["success"]
            if succ_val is False or str(succ_val).strip().lower() in ("false", "0"):
                is_error = True
                err_type = err_type or "SoftError"
                err_msg = str(body.get("message") or body.get("error") or body.get("details") or "success is false")

        if not is_error and "ok" in body:
            ok_val = body["ok"]
            if ok_val is False or str(ok_val).strip().lower() in ("false", "0"):
                is_error = True
                err_type = err_type or "SoftError"
                err_msg = str(body.get("message") or body.get("error") or body.get("details") or "ok is false")

        # 3. Standard error keys (including is_error / isError)
        if not is_error:
            for err_k in self.DEFAULT_ERROR_KEYS:
                if err_k in body:
                    err_v = body[err_k]
                    if self._is_truthy_error(err_v):
                        is_error = True
                        err_type = err_type or "SoftError"
                        if isinstance(err_v, bool):
                            err_msg = str(
                                body.get("message")
                                or body.get("error")
                                or body.get("details")
                                or f"{err_k} is true"
                            )
                        else:
                            err_msg = str(err_v)
                        break

        # 4. Recurse into known nested envelope dicts (e.g. {"http_status": 200, "data": {"status": "failed"}})
        if not is_error and depth < self.max_envelope_depth:
            for env_key in self.ENVELOPE_KEYS:
                nested = body.get(env_key)
                if isinstance(nested, dict):
                    n_err, n_sc, n_type, n_msg = self._inspect_dict_for_errors(nested, depth=depth + 1)
                    if n_err:
                        is_error = True
                        if n_sc is not None and n_sc >= 400:
                            status_code = n_sc
                        err_type = n_type or "SoftError"
                        err_msg = n_msg
                        break

        return is_error, status_code, err_type, err_msg

    def _extract_provenance(
        self,
        body: Any,
    ) -> Tuple[Dict[str, Any], List[float], List[str], Optional[int]]:
        """
        Extract bounded provenance facts (key-value pairs, numeric literals, entity IDs,
        and record count) from a payload while redacting sensitive keys.
        """
        extracted_values: Dict[str, Any] = {}
        numeric_values: List[float] = []
        seen_numbers: Set[float] = set()
        entity_ids: List[str] = []
        seen_ids: Set[str] = set()
        record_count: Optional[int] = None

        if isinstance(body, list):
            record_count = len(body)
        elif isinstance(body, dict):
            for ck in self.RECORD_COUNT_KEYS:
                v = body.get(ck)
                if isinstance(v, int) and not isinstance(v, bool):
                    record_count = v
                    break
            if record_count is None:
                for container_k in self.DATA_CONTAINER_KEYS:
                    cv = body.get(container_k)
                    if isinstance(cv, list):
                        record_count = len(cv)
                        break

        def _is_entity_key(path_key: str) -> bool:
            leaf = path_key.rsplit(".", 1)[-1].split("[", 1)[0].lower()
            return any(leaf == tok or leaf.endswith(f"_{tok}") or leaf.startswith(f"{tok}_") for tok in ENTITY_ID_KEY_TOKENS)

        def _walk(node: Any, prefix: str = "", depth: int = 0) -> None:
            if len(extracted_values) >= self.max_extracted_values or depth > 4:
                return

            if node is None or isinstance(node, bool):
                if prefix and len(extracted_values) < self.max_extracted_values:
                    extracted_values[prefix] = node
                return

            if isinstance(node, (int, float)):
                fval = float(node)
                if fval not in seen_numbers and len(numeric_values) < 64:
                    seen_numbers.add(fval)
                    numeric_values.append(fval)
                if prefix and len(extracted_values) < self.max_extracted_values:
                    extracted_values[prefix] = node
                return

            if isinstance(node, str):
                clipped = node if len(node) <= 256 else node[:256] + "...[truncated]"
                if prefix and len(extracted_values) < self.max_extracted_values:
                    extracted_values[prefix] = clipped
                if prefix and _is_entity_key(prefix) and clipped and clipped != "[REDACTED]":
                    if clipped not in seen_ids and len(entity_ids) < 64:
                        seen_ids.add(clipped)
                        entity_ids.append(clipped)
                return

            if isinstance(node, dict):
                for k, v in node.items():
                    if len(extracted_values) >= self.max_extracted_values:
                        break
                    sk = str(k)
                    path = f"{prefix}.{sk}" if prefix else sk
                    if self.redact_secrets and is_sensitive_key(sk):
                        extracted_values[path] = "[REDACTED]"
                        continue
                    _walk(v, path, depth + 1)
                return

            if isinstance(node, (list, tuple)):
                for i, item in enumerate(node[:10]):
                    if len(extracted_values) >= self.max_extracted_values:
                        break
                    path = f"{prefix}[{i}]" if prefix else f"[{i}]"
                    _walk(item, path, depth + 1)

        _walk(body)
        return extracted_values, numeric_values, entity_ids, record_count

    def normalize(
        self,
        payload: Any,
        status: str = "success",
        error: Optional[str] = None,
        error_type: Optional[str] = None,
    ) -> FactMatrix:
        """
        Produce a normalized FactMatrix from raw tool output or error.
        """
        # If execution already failed with an unhandled exception or exception object passed
        if status == "error" or error is not None:
            return FactMatrix(
                is_error=True,
                status_code=500,
                error_type=error_type or "ToolExecutionError",
                error_message=error,
                is_empty=True,
                payload_sha256=FactMatrix.compute_sha256(error),
            )

        if isinstance(payload, BaseException):
            return FactMatrix(
                is_error=True,
                status_code=500,
                error_type=type(payload).__name__,
                error_message=str(payload) or repr(payload),
                is_empty=True,
                payload_sha256=FactMatrix.compute_sha256(str(payload)),
            )

        # Check for HTTP Response objects (httpx, requests, etc.)
        status_code: Optional[int] = None
        extracted_body: Any = payload

        if hasattr(payload, "status_code"):
            sc = getattr(payload, "status_code")
            if isinstance(sc, int) and not isinstance(sc, bool):
                status_code = sc
            if hasattr(payload, "json") and callable(payload.json):
                try:
                    extracted_body = payload.json()
                except Exception:
                    extracted_body = getattr(payload, "text", str(payload))
            elif hasattr(payload, "text"):
                extracted_body = getattr(payload, "text")

        # Check for Subprocess / CLI exit codes (CompletedProcess)
        is_error = False
        extracted_error_msg: Optional[str] = None
        extracted_error_type: Optional[str] = None

        for exit_attr in ("returncode", "exit_code", "exitcode"):
            if hasattr(payload, exit_attr):
                code = getattr(payload, exit_attr)
                if isinstance(code, int) and not isinstance(code, bool) and code != 0:
                    is_error = True
                    status_code = code
                    extracted_error_type = "NonZeroExitCode"
                    stderr = getattr(payload, "stderr", "")
                    extracted_error_msg = f"Process exited with code {code}: {stderr}"

        # Emptiness check on extracted body
        is_empty = False
        if extracted_body is None:
            is_empty = True
        elif isinstance(extracted_body, (list, dict, str, tuple, set)) and len(extracted_body) == 0:
            is_empty = True

        data_keys: List[str] = []
        records_mutated: Optional[int] = None

        # Check HTTP status code failure
        if status_code is not None and isinstance(status_code, int) and status_code >= 400:
            is_error = True
            extracted_error_type = f"HTTP_{status_code}_Error"
            extracted_error_msg = f"HTTP Status {status_code}"

        # Inspect dictionary bodies for soft errors, status codes, custom keypaths, and metadata
        if isinstance(extracted_body, dict):
            data_keys = [str(k) for k in extracted_body.keys()]

            # 1. Explicit custom error keypaths (highest precedence)
            custom_err_matched = False
            for keypath in self.custom_error_keypaths:
                val = resolve_keypath(extracted_body, keypath)
                if self._is_truthy_error(val):
                    is_error = True
                    custom_err_matched = True
                    extracted_error_msg = f"Soft failure detected at keypath '{keypath}': {val}"
                    extracted_error_type = extracted_error_type or "SoftError"
                    break

            # 2. Explicit custom success keypaths
            custom_success_override = False
            if not custom_err_matched and self.custom_success_keypaths:
                for keypath in self.custom_success_keypaths:
                    val = resolve_keypath(extracted_body, keypath)
                    if val is None:
                        continue
                    if val is False or str(val).strip().lower() in ("false", "0", "error", "failed", "failure"):
                        is_error = True
                        extracted_error_type = extracted_error_type or "SoftError"
                        extracted_error_msg = f"Success invariant failed at keypath '{keypath}': {val}"
                        break
                    if val is True or str(val).strip().lower() in self.SUCCESS_STATUS_VALUES:
                        custom_success_override = True

            # 3. Built-in top-level + nested envelope error inspection
            if not is_error and not custom_success_override:
                d_err, d_sc, d_type, d_msg = self._inspect_dict_for_errors(extracted_body)
                if d_sc is not None and status_code is None:
                    status_code = d_sc
                if d_err:
                    is_error = True
                    if d_sc is not None and d_sc >= 400:
                        status_code = d_sc
                    extracted_error_type = extracted_error_type or d_type
                    extracted_error_msg = extracted_error_msg or d_msg
            else:
                # Still extract status_code if not set yet
                if status_code is None:
                    for sc_key in ("status_code", "statusCode", "code", "http_status"):
                        if sc_key in extracted_body:
                            v = extracted_body[sc_key]
                            if isinstance(v, int) and not isinstance(v, bool):
                                status_code = v
                                break
                            if isinstance(v, str) and v.isdigit():
                                status_code = int(v)
                                break

            # 4. Extract mutation counts (excluding booleans)
            for mut_k in self.MUTATION_KEYS:
                if mut_k in extracted_body:
                    mv = extracted_body[mut_k]
                    if isinstance(mv, (int, float)) and not isinstance(mv, bool):
                        records_mutated = int(mv)
                        break

            # 5. Check data containers (top-level or 1-level nested envelope) for emptiness
            if not is_empty and not is_error:
                for container_k in self.DATA_CONTAINER_KEYS:
                    if container_k in extracted_body:
                        container_val = extracted_body[container_k]
                        if container_val is None or (isinstance(container_val, (list, dict, set, tuple)) and len(container_val) == 0):
                            is_empty = True
                            break
                        if isinstance(container_val, dict):
                            for inner_k in self.DATA_CONTAINER_KEYS:
                                if inner_k in container_val:
                                    inner_val = container_val[inner_k]
                                    if inner_val is None or (isinstance(inner_val, (list, dict, set, tuple)) and len(inner_val) == 0):
                                        is_empty = True
                                        break
                            if is_empty:
                                break

        elif isinstance(extracted_body, list):
            data_keys = [f"item[{i}]" for i in range(min(len(extracted_body), 5))]

        extracted_values, numeric_values, entity_ids, record_count = self._extract_provenance(extracted_body)
        payload_hash = FactMatrix.compute_sha256(extracted_body)

        return FactMatrix(
            is_error=is_error,
            status_code=status_code if status_code is not None else (200 if not is_error else 500),
            error_type=extracted_error_type,
            error_message=extracted_error_msg,
            is_empty=is_empty,
            records_mutated=records_mutated,
            record_count=record_count,
            data_keys=data_keys,
            extracted_values=extracted_values,
            numeric_values=numeric_values,
            entity_ids=entity_ids,
            payload_sha256=payload_hash,
        )
