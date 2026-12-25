"""Sequential RuleArena runner. A batch directory identifies one frozen retry cohort."""
from __future__ import annotations

import ast
import copy
import fcntl
import hashlib
import json
import operator
import os
import re
import socket
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from decimal import Decimal, DecimalException, ROUND_HALF_UP, ROUND_CEILING, ROUND_FLOOR, localcontext
from pathlib import Path
from urllib.parse import urlsplit

MAX_STEPS = 30
DEFAULT_SEED = 20261207
BASE = "Complete the requested task and return the answer as a single JSON object."


def request_parameters(environ):
    model = environ.get("RULEARENA_MODEL", "gpt-6-luna").strip()
    effort = environ.get("RULEARENA_REASONING_EFFORT", "none").strip()
    if not model or not effort:
        raise ValueError("RULEARENA_MODEL and RULEARENA_REASONING_EFFORT must be nonempty")
    return {"model": model, "reasoning_effort": effort, "temperature": 0.0,
            "parallel_tool_calls": False, "max_completion_tokens": 4096}


PARAMETERS = request_parameters(os.environ)
MODEL = PARAMETERS["model"]


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as tmp:
        json.dump(value, tmp, ensure_ascii=False, indent=2, allow_nan=False)
        tmp.write("\n")
    os.replace(tmp.name, path)


def freeze(path, value):
    if Path(path).exists():
        if load(path) != value:
            raise ValueError(f"Frozen inputs differ from {path}")
    else:
        save(path, value)


# Canonical SHA-256 of legacy Round 4 manifests. Each includes
# the old runner hashes. Only these interrupted source runs need an upgrade.
RUNNER_RELEASE = Path(__file__).resolve().parents[1] / "runner_release.json"
ROUND4_SOURCE_MANIFESTS = {
    "campaign_manifest.json": {
        "f578fa9c70f772ef757ebcb4ef3858d37ca8d2916714ea6e20921796dcbbd45b",
        "29259103432672d83c897acab70e78a02cdcfe34747b0df0826a84a1e1359085",
    },
    "batch_manifest.json": {
        "e9e298def1de9fce91e510f02cb2ad2275a2f620788338155358b29aac12e75c",
        "33373dbe693a1d4a27456473bff6189c3129faa32f68588c5e8940dfa6889e30",
    },
}


def original_manifest(document):
    return {k:v for k,v in document.items() if k not in ("resumed_runs", "authorized_runner_updates")}


def execution_manifest(path, expected, workers, authorized_network_retries):
    """Keep original input identity. Atomically append execution changes under the caller's lock."""
    existing = load(path) if path.exists() else {}
    original = original_manifest(existing) if path.exists() else expected
    identity = digest(original)
    campaign = path.name == "campaign_manifest.json"
    files_key = "hashes" if campaign else "files"
    runners = ("src/episode.py", "src/campaign.py") if campaign else ("src/episode.py",)
    current = dict(expected)
    if campaign and "workers" in original:
        current["workers"] = original["workers"]  # Keep the launch count in the cell identity.
    error = f"Frozen inputs differ from {path}"
    updates = existing.get("authorized_runner_updates", [])
    if type(updates) is not list or len(updates) > 1:
        raise ValueError(error)
    if updates or digest(current) != identity:
        if identity not in ROUND4_SOURCE_MANIFESTS[path.name]:
            raise ValueError(error)
        old_files = original[files_key]
        new_files = current[files_key]
        old = {k:old_files[k] for k in runners}
        new = {k:new_files.get(k) for k in runners}
        # All non-runner hashes, file membership, ordered cell digests and
        # experiment settings must compare equal before recording a migration.
        release = load(RUNNER_RELEASE)
        if (any(old[k] != release["from"].get(k) or new[k] != release["to"].get(k) for k in runners)
                or digest({**current, files_key:{**new_files, **old}}) != identity):
            raise ValueError(error)
        transition = {"from":old, "to":new, "authorized_by":"--authorize-network-retries"}
        if updates:
            if not isinstance(updates[0],dict) or any(updates[0].get(k)!=v for k,v in transition.items()):
                raise ValueError(error)
        elif authorized_network_retries:
            updates = [dict(transition, utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))]
        else:
            raise ValueError(error + ". The Round 4 runner upgrade requires --authorize-network-retries.")
    log = existing.get("resumed_runs", [])
    if type(log) is not list:
        raise ValueError(error)
    settings = {"workers":workers, "authorized_network_retries":authorized_network_retries}
    if not log or any(log[-1].get(k)!=v for k,v in settings.items()):
        log = [*log, dict(settings, utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))]
    document = dict(original, resumed_runs=log)
    if updates:
        document["authorized_runner_updates"] = updates
    if document != existing:
        save(path, document)
    return identity


@contextmanager
def locked(directory):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def eval_math(expression):
    """Bounded decimal arithmetic with no names, attributes, indexing or statements."""
    if not isinstance(expression, str) or len(expression) > 1200:
        raise ValueError("Expected an arithmetic expression of at most 1200 characters")
    expr = expression.strip()
    tree = ast.parse(expr, mode="eval")
    if sum(1 for _ in ast.walk(tree)) > 256:
        raise ValueError("Expression exceeds the operation limit")
    operations = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
                  ast.Div: operator.truediv}

    def number(node):
        if isinstance(node, ast.Constant) and type(node.value) in (float, int):
            value = Decimal(ast.get_source_segment(expr, node).replace("_", ""))
        elif isinstance(node, ast.UnaryOp) and type(node.op) in (ast.USub, ast.UAdd):
            value = number(node.operand)
            if isinstance(node.op, ast.USub):
                value = -value
        elif isinstance(node, ast.BinOp):
            left, right = number(node.left), number(node.right)
            if isinstance(node.op, ast.Pow) and right == int(right) and abs(right) <= 24:
                value = left ** int(right)
            elif isinstance(node.op, (ast.Mod, ast.FloorDiv)):
                floor = (left / right).to_integral_value(rounding=ROUND_FLOOR)
                value = floor if isinstance(node.op, ast.FloorDiv) else left - floor * right
            elif type(node.op) in operations:
                value = operations[type(node.op)](left, right)
            else:
                raise ValueError("Unsupported operation or exponent")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
            name = node.func.id
            args = [number(arg) for arg in node.args]
            if name in ("min", "max") and args:
                value = (min if name == "min" else max)(args)
            elif name == "abs" and len(args) == 1:
                value = abs(args[0])
            elif name in ("floor", "ceil") and len(args) == 1:
                value = args[0].to_integral_value(rounding=ROUND_FLOOR if name == "floor" else ROUND_CEILING)
            elif name in ("round", "round_half_up") and len(args) in (1, 2):
                places = args[1] if len(args) == 2 else Decimal(0)
                if places != int(places) or abs(places) > 15:
                    raise ValueError("Precision must be an integer from -15 to 15")
                if name == "round_half_up":
                    value = args[0].quantize(Decimal(1).scaleb(-int(places)), rounding=ROUND_HALF_UP)
                else:
                    value = round(args[0], int(places))
            else:
                raise ValueError("Use min, max, abs, floor, ceil, round or round_half_up with numeric arguments")
        else:
            raise ValueError("Expected numbers and arithmetic operations")
        if not value.is_finite() or (value and abs(value.adjusted()) > 100):
            raise ValueError("Value outside numeric range")
        return value

    with localcontext() as ctx:
        ctx.prec = 36
        try:
            return format(number(tree.body), "f")
        except (ArithmeticError, DecimalException) as error:
            raise ValueError("Undefined arithmetic result") from error


def _tool(name, description, properties):
    return {"type": "function", "function": {"name": name, "description": description,
            "parameters": {"type": "object", "properties": properties,
                           "required": list(properties), "additionalProperties": False}}}


MATH_TOOL = _tool("eval_math", "Calculate an arithmetic expression. Supports +, -, *, /, //, %, **, min, max, abs, floor, ceil, round and round_half_up.",
                  {"expression": {"type": "string"}})


def tools_for(domain):
    return [
        _tool(domain.GETTER_NAME, "Retrieve the structured inputs for the specified task.",
              {domain.ID_FIELD: {"type": "string"}}),
        MATH_TOOL, _tool("list_manual_sections", "List the available manual sections and page counts.", {}),
        _tool("read_manual_page", "Read one numbered page from a manual section.",
              {"section_id": {"type": "string"}, "page": {"type": "integer", "minimum": 1}}),
    ]


def _official_client():
    api_key = (os.environ.get("RULEARENA_API_KEY") or os.environ.get("OPENAI_API_KEY") or "").strip()
    if not api_key:
        raise RuntimeError("Set OPENAI_API_KEY or RULEARENA_API_KEY before running live evaluations")
    base_url = (
        os.environ.get("RULEARENA_API_BASE_URL")
        or os.environ.get("OPENAI_BASE_URL")
        or "https://api.openai.com/v1"
    ).strip()
    parsed = urlsplit(base_url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc or parsed.query or parsed.fragment:
        raise RuntimeError("API base URL must be a clean HTTP(S) URL without query or fragment")
    from openai import OpenAI
    base_clean = base_url.rstrip("/")
    return OpenAI(base_url=base_clean, api_key=api_key, timeout=180, max_retries=0), base_clean + "/chat/completions"


def _redact_error_text(text):
    return re.sub(r"(?:sk-[A-Za-z0-9_-]+|Bearer\s+[^\s,]+)", "[redacted]", text)


def _error(error):
    status = getattr(error, "status_code", None)
    err_type = type(error).__name__
    reason = str(error)
    # Protect credentials if an upstream exception echoes an Authorization header.
    reason = _redact_error_text(reason)
    return {"type": err_type, "message": reason[:1500], "status_code": status,
            "request_id": getattr(error, "request_id", None),
            "network": isinstance(error, (ConnectionError, TimeoutError)) or
            err_type in ("APIConnectionError", "APITimeoutError") or
            status in (408, 409, 429, 500, 502, 503, 504)}


def _diagnose(client):
    try:
        model = client.models.retrieve(MODEL)
        return {"reachable": True, "model": getattr(model, "id", MODEL)}
    except Exception as error:
        return {"reachable": False, "error": _error(error)}


def _exchange(directory, client, endpoint, payload):
    """Replay a durable step, or issue exactly one SDK call for a new step."""
    directory.mkdir(parents=True, exist_ok=True)
    provider_label = "OpenAI" if urlsplit(endpoint).netloc == "api.openai.com" else (urlsplit(endpoint).netloc or "custom")
    req = {"request": payload, "request_sha256": digest(payload), "endpoint": endpoint,
           "provider": provider_label, "transport": "openai_sdk", "sdk_max_retries": 0}
    request_file = directory / "request.json"
    receipt_file = directory / "receipt.json"
    if request_file.exists():
        freeze(request_file, req)
    if receipt_file.exists():
        if not request_file.exists():
            raise ValueError(f"Missing request for {receipt_file}")
        receipt = load(receipt_file)
        if (receipt["request_sha256"] != req["request_sha256"] or
                receipt["response_sha256"] != digest(receipt["response"])):
            raise ValueError(f"Invalid receipt at {receipt_file}")
        return receipt
    if request_file.exists():
        # The process previously stopped after persisting its outbound intent.
        # Preserve ambiguity and count any later resend as a new retry.
        error = {"type": "InterruptedDispatch", "message": "Dispatch recorded without response",
                 "network": True}
        body, request_id = None, None
    else:
        save(request_file, req)
        try:
            res = client.chat.completions.create(**payload)
        except Exception as exc:
            error = _error(exc)
            response = getattr(exc, "response", None)
            error_text = getattr(response, "text", None)
            body = {"body": _redact_error_text(error_text) if isinstance(error_text, str) else None,
                    "status_code": error["status_code"]}
            request_id = error["request_id"]
        else:
            body = res.model_dump(mode="json")
            error = None
            request_id = getattr(res, "_request_id", None)
    receipt = {"request_sha256": req["request_sha256"], "response_sha256": digest(body),
               "response": body, "request_id": request_id, "error": error,
               "endpoint": endpoint, "provider": provider_label, "time_unix": time.time(),
               "first_turn_prompt_tokens": ((body or {}).get("usage") or {}).get("prompt_tokens")}
    save(receipt_file, receipt)
    return receipt


def _completed(receipt):
    """Return a usable API message or an explicit transport/protocol reason."""
    if receipt["error"]:
        return None, receipt["error"]
    body = receipt["response"] or {}
    choices = body.get("choices") or []
    if (not choices or choices[0].get("finish_reason") not in ("stop", "tool_calls") or
            not isinstance(choices[0].get("message"), dict)):
        reason = str(choices[0].get("finish_reason")) if choices else "missing choices"
        return None, {"type": "IncompleteResponse", "message": reason, "network": False}
    return choices[0]["message"], None


def official_text(directory, messages, seed=DEFAULT_SEED, *, _transport=None):
    """Single generation for extraction/revision with a durable request and response."""
    directory = Path(directory)
    with locked(directory):
        client, endpoint = _transport or _official_client()
        payload = dict(PARAMETERS, messages=messages, seed=seed, tools=[MATH_TOOL], tool_choice="none")
        for i in range(4):
            path = directory / f"attempt-{i}"
            receipt = _exchange(path, client, endpoint, payload)
            msg, error = _completed(receipt)
            if not error and not msg.get("tool_calls") and isinstance(msg.get("content"), str):
                return msg["content"], receipt
            if not error or not error.get("network"):
                raise RuntimeError(f"Card generation failed at {path}: {error or 'missing text'}")
            diagnostic = _diagnose(client)
            save(path / "connection.json", diagnostic)
            if not diagnostic["reachable"]:
                raise RuntimeError(f"Card generation endpoint unreachable at {path}")
        raise RuntimeError(f"Card generation exhausted its transport retries at {directory}")


def _finite_json(content):
    def reject_constant(token):
        raise ValueError(f"Invalid JSON number: {token}")
    def bounded_float(token):
        value = float(token)
        if not Decimal(str(value)).is_finite():
            raise ValueError("JSON number exceeds the supported range")
        return value
    return json.loads(content, parse_constant=reject_constant, parse_float=bounded_float)


def _validate_id(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", value):
        raise ValueError(f"Invalid unit identifier: {value!r}")
    return value


def key(job):
    repeat = job.get("round", 1)
    if type(repeat) is not int or repeat < 1:
        raise ValueError("round must be a positive integer")
    return _validate_id(job["task"]["id"]), _validate_id(job["arm"]), repeat


def _initial(job, domain):
    if job.get("prefix") is not None:
        prefix = job["prefix"]
        if not (prefix and prefix[-1]["role"] == "assistant" and not prefix[-1].get("tool_calls")
                and job.get("feedback")):
            raise ValueError("A branch requires a completed submission prefix and feedback")
        return copy.deepcopy(prefix) + [{"role": "user", "content": job["feedback"]}]
    system = BASE
    if job.get("card"):
        system += "\n\nMemory:\n" + job["card"]
    if job.get("instruction"):
        system += "\n\n" + job["instruction"]
    identifier = domain.get_instance(job["task"]).get(domain.ID_FIELD, job["task"]["id"])
    return [{"role": "system", "content": system}, {"role": "user",
            "content": f"{domain.ID_FIELD}: {identifier}\n{domain.OUTPUT_SCHEMA}"}]


def _dispatch(name, raw_args, job, domain):
    try:
        args = json.loads(raw_args)
        if not isinstance(args, dict):
            raise ValueError("Arguments must be an object")
        if name == domain.GETTER_NAME:
            instance = domain.get_instance(job["task"])
            identifier = instance.get(domain.ID_FIELD, job["task"]["id"])
            if args != {domain.ID_FIELD: identifier}:
                raise ValueError("Unknown task identifier")
            result = instance
        elif name == "eval_math" and set(args) == {"expression"}:
            result = {"value": eval_math(args["expression"])}
        elif name == "list_manual_sections" and not args:
            result = domain.list_manual_sections(job["snapshot"])
        elif name == "read_manual_page" and set(args) == {"section_id", "page"}:
            if (not isinstance(args["section_id"], str) or type(args["page"]) is not int or
                    args["page"] < 1):
                raise ValueError("Specify a section and a one-based page number")
            result = domain.read_manual_page(job["snapshot"], args["section_id"], args["page"])
        else:
            raise ValueError("Unknown tool or invalid arguments")
    except (ValueError, KeyError, IndexError, SyntaxError, TypeError) as error:
        # Tool errors expose only model-supplied values and short messages.
        return {"error": str(error)}, False
    return result, not (isinstance(result, dict) and "error" in result)


def _episode(path, job, domain, transport, previous):
    client, endpoint = transport
    tid, arm, repeat = key(job)
    initial = _initial(job, domain)
    prefix_hash = digest(job["prefix"]) if job.get("prefix") else None
    start = 1
    messages, actions, pages, usage = initial, [], [], {"prompt_tokens": 0, "completion_tokens": 0}
    first_prompt = None
    if previous:
        messages = load(previous["messages_path"])
        start = previous["next_step"]
        actions, pages = list(previous["tool_actions"]), list(previous["pages"])
        first_prompt = previous["first_turn_prompt_tokens"]
        usage = dict(previous["usage"])
    base = {"task_id": tid, "arm": arm, "round": repeat, "snapshot": job["snapshot"],
            "split": job["task"].get("split"), "stratum": job["task"].get("stratum"),
            "seed": job.get("seed", DEFAULT_SEED),
            "prefix_sha256": prefix_hash, "provider": ("OpenAI" if urlsplit(endpoint).netloc == "api.openai.com" else (urlsplit(endpoint).netloc or "custom")), "endpoint": endpoint,
            "messages_path": str((path / "messages.json").resolve()), "tool_actions": actions, "pages": pages,
            "usage": usage, "max_steps": MAX_STEPS, "replayed_prefix_steps": start - 1}
    tool_schema = tools_for(domain)
    for step in range(start, MAX_STEPS + 1):
        payload = dict(PARAMETERS, messages=messages, seed=base["seed"], tools=tool_schema,
                       tool_choice="none" if step == MAX_STEPS else "auto")
        rec = _exchange(path / f"step-{step:02d}", client, endpoint, payload)
        msg, error = _completed(rec)
        if error:
            outcome = {"status": "UNKNOWN", "cause": error, "next_step": step,
                       "resume_prefix": True, "prediction": None}
            break
        response_usage = rec["response"].get("usage") or {}
        if step == 1:
            first_prompt = response_usage.get("prompt_tokens")
        for token_key in usage:
            usage[token_key] += response_usage.get(token_key) or 0
        calls = msg.get("tool_calls") or []
        if len(calls) > 1 or (calls and step == MAX_STEPS):
            outcome = {"status": "UNKNOWN", "cause": {"type": "SequentialProtocolViolation",
                       "message": "Provider returned prohibited tool actions", "network": False},
                       "next_step": step, "resume_prefix": False, "prediction": None}
            break
        if calls:
            call = calls[0]
            fn = call["function"]
            name, args = fn["name"], fn["arguments"]
            assistant_call = {"id": call["id"], "type": "function",
                              "function": {"name": name, "arguments": args}}
            messages.append({"role": "assistant", "content": msg.get("content"),
                             "tool_calls": [assistant_call]})
            output, ok = _dispatch(name, args, job, domain)
            action = {"step": step, "name": name, "arguments": args, "ok": ok}
            actions.append(action)
            if name == "read_manual_page" and ok:
                page = json.loads(args)
                pages.append({"section_id": page["section_id"], "page": page["page"]})
            if name == "read_manual_page" and ok and isinstance(output, dict):
                # Preserve original physical lines and table markup in the model-visible manual.
                output = output["text"]
            messages.append({"role": "tool", "tool_call_id": call["id"],
                             "content": output if isinstance(output, str) else canonical(output)})
            continue
        content = msg.get("content") or ""
        messages.append({"role": "assistant", "content": content})
        try:
            prediction = _finite_json(content)
            if not isinstance(prediction, dict):
                raise ValueError("Expected a JSON object")
        except ValueError as error:
            outcome = {"status": "FAIL", "schema_error": str(error), "prediction": None}
        else:
            outcome = dict(domain.score(job["task"], job["snapshot"], prediction), prediction=prediction)
            if outcome.get("status") not in ("PASS", "FAIL"):
                raise ValueError(f"Unexpected domain score: {outcome}")
        break
    save(path / "messages.json", messages)
    result = {**base, **outcome, "steps_used": step, "first_turn_prompt_tokens": first_prompt,
              "tools": [action["name"] for action in actions]}
    save(path / "result.json", result)
    return result


def _retry_selector():
    def retry_round(cells, latest, retry_count, explicitly_requested=False):
        unknown = [cell for cell in cells if latest(cell)["correct"] is None]
        if len(unknown) > 10 and not explicitly_requested:
            return [], unknown
        pending = [cell for cell in unknown if retry_count(cell) < 3]
        review = [cell for cell in unknown if retry_count(cell) >= 3]
        return pending, review
    return retry_round


def batch_files(directory, jobs, domain):
    if not getattr(domain, "__file__", None):
        return {}
    root = Path(domain.__file__).resolve().parents[1]
    files = {str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest()
             for folder in ("src", "frozen") for p in (root/folder).rglob("*")
             if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc"}
    path = directory/"batch_manifest.json"
    if not path.exists():
        return files
    original = original_manifest(load(path))
    if digest(original) not in ROUND4_SOURCE_MANIFESTS[path.name]:
        return files

    # The original S0 batch listed only episode.py, domain.py and frozen JSONs.
    # Its cells include the campaign digest, which binds all source and frozen files.
    # Recheck that complete inventory before comparing the original batch file set.
    campaign_path = directory.parent/"campaign_manifest.json"
    if not campaign_path.is_file():
        raise ValueError(f"Missing bound campaign manifest for the legacy source batch at {path}")
    campaign = original_manifest(load(campaign_path))
    campaign_sha = digest(campaign)
    if (campaign_sha not in ROUND4_SOURCE_MANIFESTS[campaign_path.name] or
            any(job.get("campaign_sha256") != campaign_sha for job in jobs)):
        raise ValueError(f"Frozen inputs differ from the campaign bound to {path}")
    release = load(RUNNER_RELEASE)
    runner_names = ("src/campaign.py","src/episode.py")
    if (set(release["to"]) != set(runner_names) or
            release["from"] != {k:campaign["hashes"][k] for k in runner_names} or
            files != {**campaign["hashes"], **release["to"]}):
        raise ValueError(f"Frozen inputs differ from the reviewed source and frozen files at {path}")
    return {k:files[k] for k in original["files"]}


def run_batch(directory, jobs, domain, workers=4, *, authorized_network_retries: bool = False,
              _transport=None, _retry_round=None, _retry_backoff_sec=2.5):
    """Settle the complete batch by independent task × arm × round. Resume by durable receipts."""
    directory = Path(directory).resolve()
    jobs = list(jobs)
    if any(job.get("max_steps", MAX_STEPS) != MAX_STEPS for job in jobs):
        raise ValueError(f"All episodes must use the frozen {MAX_STEPS}-turn budget")
    cells = {key(job): job for job in jobs}
    if len(cells) != len(jobs):
        raise ValueError("Duplicate task × arm × round")
    with locked(directory):
        selector = _retry_round or _retry_selector()
        transport = _transport or _official_client()
        frozen = batch_files(directory, jobs, domain)
        manifest_path = directory / "batch_manifest.json"
        if not manifest_path.exists() and (directory / "attempts").exists():
            raise ValueError(f"Missing frozen batch manifest for existing attempts at {directory}")
        batch_manifest = {"model":MODEL, "parameters":PARAMETERS, "max_steps":MAX_STEPS,
                          "host":socket.gethostname(), "endpoint":transport[1], "files":frozen,
                          "cells":[{"cell":list(k), "input_sha256":digest(v)} for k,v in cells.items()]}
        execution_manifest(manifest_path, batch_manifest, workers, authorized_network_retries)
        histories = {}
        paths = {}
        for cell in cells:
            tid, arm, repeat = cell
            folder = directory / "attempts" / arm / tid / f"round-{repeat}"
            paths[cell] = folder
            histories[cell] = []
            for index, path in enumerate(sorted(folder.glob("attempt-*/result.json"))):
                row = load(path)
                if (index >= 4 or path.parent.name != f"attempt-{index}" or
                        (row["task_id"], row["arm"], row["round"]) != cell or
                        any(old["status"] != "UNKNOWN" for old in histories[cell])):
                    raise ValueError(f"Invalid retry history for {cell}")
                # Keep archived receipts byte-identical when reading a synchronized copy.
                messages = path.with_name("messages.json")
                if (Path(row["messages_path"]).parts[-6:] != messages.parts[-6:] or
                        not messages.is_file()):
                    raise ValueError(f"Missing or mismatched transcript for {path}")
                histories[cell].append(dict(row, messages_path=str(messages)))
        def run(cell):
            log = histories[cell]
            previous = log[-1] if log and log[-1].get("resume_prefix") else None
            index = len(log)
            result = _episode(paths[cell] / f"attempt-{index}", cells[cell], domain, transport, previous)
            log.append(result)

        def latest(cell):
            status = histories[cell][-1]["status"]
            return {"correct": None if status == "UNKNOWN" else (status == "PASS")}

        def unsettled():
            return [cell for cell in cells if latest(cell)["correct"] is None]

        pending = [cell for cell in cells if not histories[cell]]
        review = []
        retries = directory / "retries"

        def connection_reachable(attempts_before):
            diagnostic = _diagnose(transport[0])
            save(retries / f"connection-{attempts_before}-{time.time_ns()}.json", diagnostic)
            return diagnostic.get("reachable") is True

        with ThreadPoolExecutor(max_workers=workers) as pool:
            while True:
                list(pool.map(run, pending))
                unknown = unsettled()
                count = sum(len(log) for log in histories.values())
                network_override = (
                    authorized_network_retries and len(unknown) > 10
                    and all(histories[c][-1]["cause"].get("network") is True for c in unknown)
                    and any(len(histories[c]) < 4 for c in unknown)
                    and connection_reachable(count)
                )
                options = {"explicitly_requested": True} if network_override else {}
                pending, review = selector(cells, latest, lambda cell: len(histories[cell]) - 1, **options)
                pending, review = list(pending), list(review)
                if len(unknown) > 10 and not network_override:
                    review, pending = unknown, []
                if (len(set(pending)) != len(pending) or
                        any(c not in cells or latest(c)["correct"] is not None or len(histories[c]) >= 4
                            for c in pending)):
                    raise RuntimeError("Project retry selector proposed an ineligible unit")
                if not pending:
                    break
                network_wave = any(histories[c][-1]["cause"].get("network") is True for c in pending)
                if network_wave and not network_override and not connection_reachable(count):
                    review = unknown
                    break
                manifest = {"selected": [list(c) for c in pending], "attempts_before": count,
                            "reasons": [histories[c][-1]["cause"] for c in pending]}
                if network_override:
                    manifest["explicitly_requested"] = True
                freeze(retries / f"selection-{count}.json", manifest)
                if network_wave and _retry_backoff_sec > 0:
                    time.sleep(_retry_backoff_sec)
        diagnostics = [load(p) for p in sorted(retries.glob("connection-*.json"),
                                               key=lambda p: int(p.stem.split("-")[-1]))]
        meta = {"planned": len(cells), "review_required": [list(c) for c in review],
                "question_retries": sum(len(log) - 1 for log in histories.values()),
                "unknown": [{"cell": list(c), "cause": histories[c][-1]["cause"],
                             "retries_used": len(histories[c]) - 1} for c in unsettled()],
                "connection_diagnostics": diagnostics, "sdk_retries": 0,
                "http_request_intents": 0, "repeated_request_intents": 0, "dispatch_without_receipt": 0}
        for folder in paths.values():
            seen = set()
            for p in sorted(folder.glob("attempt-*/step-*/receipt.json")):
                receipt = load(p)
                req_hash = receipt["request_sha256"]
                meta["http_request_intents"] += 1
                meta["repeated_request_intents"] += int(req_hash in seen)
                meta["dispatch_without_receipt"] += int((receipt["error"] or {}).get("type") == "InterruptedDispatch")
                seen.add(req_hash)
        meta["http_resends"] = meta["repeated_request_intents"]
        retry_manifest = directory / "retry_manifest.json"
        if retry_manifest.exists():
            previous = load(retry_manifest)
            if previous != meta:
                freeze(retries / f"settlement-{digest(previous)}.json", previous)
        save(retry_manifest, meta)
        rows = [histories[c][-1] for c in cells]
        save(directory / "settled.json", rows)
        return rows
