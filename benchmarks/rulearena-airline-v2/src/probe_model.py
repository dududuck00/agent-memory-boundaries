"""List gateway models or check their tool round trip on synthetic arithmetic."""
import argparse
import json
import os
from decimal import Decimal
from pathlib import Path

import domain
import episode


def probe(directory, client, endpoint, parameters):
    messages = [{"role": "user", "content": 'Use eval_math to multiply 17 by 23. '
                 'Then return only a JSON object with the numeric result in "answer".'}]
    request = dict(parameters, seed=episode.DEFAULT_SEED, tools=episode.tools_for(domain))
    for turn, choice in enumerate(("auto", "none"), 1):
        receipt = episode._exchange(directory / f"step-{turn:02d}", client, endpoint,
                                    dict(request, messages=messages, tool_choice=choice))
        message, error = episode._completed(receipt)
        if error:
            return {"passed": False, "step": turn, "error": error}
        calls = message.get("tool_calls") or []
        if turn == 2:
            try:
                result = episode._finite_json(message.get("content") or "")
            except ValueError:
                result = None
            return {"passed": not calls and result == {"answer": 391},
                    "step": turn, "check": "final_json_answer"}
        if len(calls) != 1 or not isinstance(calls[0], dict):
            return {"passed": False, "step": turn, "check": "single_eval_math_call"}
        call = calls[0]
        function = call.get("function") or {}
        if (call.get("type") != "function" or not call.get("id") or not isinstance(function, dict) or
                function.get("name") != "eval_math" or not isinstance(function.get("arguments"), str)):
            return {"passed": False, "step": turn, "check": "single_eval_math_call"}
        value, ok = episode._dispatch("eval_math", function["arguments"], {}, domain)
        if not ok or Decimal(value["value"]) != 391:
            return {"passed": False, "step": turn, "check": "multiplication_result"}
        # The production runner echoes only the function call ID, name, arguments, and assistant content.
        normalized = {"id": call["id"], "type": "function",
                      "function": {"name": "eval_math", "arguments": function["arguments"]}}
        messages += [{"role": "assistant", "content": message.get("content"), "tool_calls": [normalized]},
                     {"role": "tool", "tool_call_id": call["id"], "content": episode.canonical(value)}]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Fresh dedicated probe directory, outside runs/")
    parser.add_argument("--model", action="append", default=[], help="Candidate model ID; repeat for multiple candidates")
    parser.add_argument("--effort", default="low")
    args = parser.parse_args()
    if not all(os.environ.get(k, "").strip() for k in ("RULEARENA_API_BASE_URL", "RULEARENA_API_KEY")):
        parser.error("Set RULEARENA_API_BASE_URL and RULEARENA_API_KEY for the designated gateway")
    client, endpoint = episode._official_client()
    runs = Path(__file__).resolve().parents[1]/"runs"
    if args.output.resolve().is_relative_to(runs):
        parser.error("Choose a dedicated probe directory outside the evaluation runs")
    args.output.mkdir(parents=True, exist_ok=False)
    try:
        inventory = {"ids": sorted(m.id for m in client.models.list())}
    except Exception as error:
        inventory = {"error": episode._error(error)}
    episode.save(args.output/"models.json", dict(inventory, endpoint=str(client.base_url)))
    print(json.dumps(inventory), flush=True)
    any_passed = False
    for index, model in enumerate(dict.fromkeys(args.model), 1):
        parameters = episode.request_parameters({"RULEARENA_MODEL": model, "RULEARENA_REASONING_EFFORT": args.effort})
        dest = args.output/f"candidate-{index}"
        result = probe(dest, client, endpoint, parameters)
        summary = dict(result, parameters=parameters, endpoint=endpoint)
        episode.save(dest/"summary.json", summary)
        print(json.dumps(summary), flush=True)
        any_passed |= result["passed"]
    return 0 if any_passed or (not args.model and "ids" in inventory) else 1


if __name__ == "__main__":
    raise SystemExit(main())
