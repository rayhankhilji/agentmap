"""The tools as every form of the interface sees them: loaded, described, validated and called here."""

from __future__ import annotations

import asyncio
import difflib
import functools
import importlib
import importlib.util
import inspect
import json
import re
import traceback
from typing import Annotated, Any, get_args, get_origin, get_type_hints

from pydantic import BaseModel, ConfigDict, ValidationError, create_model

from agentmap.core import AgentMapError, Tool, Workspace
from agentmap.core import registry as _registry

REPOSITORY = "https://github.com/rayhankhilji/agentmap"

broken: dict[str, str] = {}  # area -> why its tools could not be loaded


@functools.cache
def tools() -> dict[str, Tool]:
    """All tools by name. An area that fails to import is noted in `broken` and takes no other with it."""
    for area in _registry.AREAS:
        module = f"agentmap.{area}.tools"
        try:
            if importlib.util.find_spec(module):
                importlib.import_module(module)
        except Exception as e:
            broken[area] = f"{type(e).__name__}: {e}"
    return {t.name: t for t in sorted(_registry._tools.values(), key=lambda t: t.name) if t.area != "custom"}


def find(name: str) -> Tool:
    known = tools()
    found = known.get(name) or known.get(name.replace("-", "_"))
    if found:
        return found
    near = difflib.get_close_matches(name, known, n=3, cutoff=0.5)
    hint = f"; similar: {', '.join(near)}" if near else f"; available: {', '.join(known)}"
    raise AgentMapError(f"there is no tool {name!r}{hint}")


@functools.cache
def arguments(tool: Tool) -> type[BaseModel]:
    """A pydantic model of the function's parameters. Unknown names are refused, not ignored."""
    hints = get_type_hints(tool.fn, include_extras=True)
    fields: dict[str, Any] = {}
    for p in inspect.signature(tool.fn).parameters.values():
        default = ... if p.default is p.empty else p.default
        fields[p.name] = (hints.get(p.name, Any), default)
    return create_model(f"{tool.name}_arguments", __config__=ConfigDict(extra="forbid"), **fields)


def _slim(node: Any, defs: dict[str, Any]) -> Any:
    """Drop what costs context and tells nothing: titles, null alternatives, references."""
    if isinstance(node, list):
        return [_slim(n, defs) for n in node]
    if not isinstance(node, dict):
        return node
    if "$ref" in node:
        target = defs[node["$ref"].rsplit("/", 1)[-1]]
        return _slim({**target, **{k: v for k, v in node.items() if k != "$ref"}}, defs)
    options = node.get("anyOf")
    if options and {"type": "null"} in options:
        rest = [o for o in options if o != {"type": "null"}]
        node = {k: v for k, v in node.items() if k != "anyOf"}
        node = {**rest[0], **node} if len(rest) == 1 else {**node, "anyOf": rest}
        return _slim(node, defs)
    out = {}
    for key, value in node.items():
        if key == "title" and isinstance(value, str) or key == "default" and value is None:
            continue
        # The names under "properties" are parameters, so a parameter called "title" stays.
        out[key] = (
            {k: _slim(v, defs) for k, v in value.items()} if key == "properties" else _slim(value, defs)
        )
    return out


@functools.cache
def schema(tool: Tool) -> dict[str, Any]:
    raw = arguments(tool).model_json_schema()
    defs = raw.pop("$defs", {})
    raw.pop("additionalProperties", None)
    return {"type": "object", "properties": {}, **_slim(raw, defs)}


def _lenient(model: type[BaseModel], given: dict[str, Any]) -> dict[str, Any]:
    """Clients send lists as JSON strings or as one bare item; both are unambiguous."""
    out = dict(given)
    for name, value in given.items():
        field = model.model_fields.get(name)
        if field is None or not isinstance(value, str):
            continue
        kinds = {get_origin(t) or t for t in (field.annotation, *get_args(field.annotation))}
        if str in kinds:
            continue
        if value[:1] in "[{":
            try:
                out[name] = json.loads(value)
            except json.JSONDecodeError:
                pass
        elif kinds & {list, tuple, set}:
            out[name] = [value]
    return out


def validate(tool: Tool, given: dict[str, Any]) -> dict[str, Any]:
    model = arguments(tool)
    try:
        parsed = model.model_validate(_lenient(model, given))
    except ValidationError as e:
        raise AgentMapError(f"{tool.name}: " + "; ".join(_problem(p, model) for p in e.errors())) from None
    return {name: getattr(parsed, name) for name in model.model_fields}


def _problem(p: dict[str, Any], model: type[BaseModel]) -> str:
    where = ".".join(str(x) for x in p["loc"])
    if p["type"] == "extra_forbidden":
        near = difflib.get_close_matches(where, model.model_fields, n=1)
        known = f"similar: {near[0]}" if near else f"parameters: {', '.join(model.model_fields) or 'none'}"
        return f"no parameter {where!r} ({known})"
    if p["type"] == "missing":
        return f"{where} is required"
    shown = repr(p.get("input"))
    message = p["msg"].removeprefix("Value error, ")
    return (
        f"{where}: {message[:1].lower()}{message[1:]}, got {shown if len(shown) < 80 else shown[:77] + '...'}"
    )


def run(tool: Tool, args: dict[str, Any]) -> Any:
    """Call a tool with validated arguments. Every failure leaves as an AgentMapError an agent can act on."""
    try:
        result = tool.fn(**args)
        return asyncio.run(result) if inspect.isawaitable(result) else result
    except AgentMapError:
        raise
    except ModuleNotFoundError as e:
        if not e.name or e.name.startswith("agentmap"):
            raise _unexpected(tool, e) from e
        raise AgentMapError(
            f"{tool.name} needs the Python package {e.name!r}, which is not in the base install. "
            f"The extra {tool.area!r} is meant to bring it: "
            f'uv tool install --force "agentmap[{tool.area}] @ git+{REPOSITORY}"'
        ) from e
    except Exception as e:
        raise _unexpected(tool, e) from e


def _unexpected(tool: Tool, e: Exception) -> AgentMapError:
    trace = "".join(traceback.format_exception(e))
    where = ""
    try:
        ws = Workspace()
        where = f" Details: {ws.path(ws.write('surface', f'errors/{tool.name}.txt', trace.encode()))}"
    except OSError:
        pass
    return AgentMapError(
        f"{tool.name} failed because of a fault in Agent Map: {type(e).__name__}: {e}.{where}"
    )


def cost(tool: Tool) -> int:
    """Approximate context tokens a client spends on this tool, at 3.6 characters per token."""
    definition = {"name": tool.name, "description": tool.description, "input_schema": schema(tool)}
    return round(len(json.dumps(definition, ensure_ascii=False)) / 3.6)


_INSTRUCTION = re.compile(
    r"\b(you (should|must|need to|can)|always|never|make sure|remember to|first call|be sure|important|"
    r"do not|don't|please|we recommend|it is recommended)\b",
    re.I,
)


def remarks(tool: Tool) -> list[str]:
    """Where a tool departs from the design guide in docs/board/surface.md."""
    found = []
    if cost(tool) > 300:
        found.append(f"costs {cost(tool)} tokens; the budget is 300")
    for m in _INSTRUCTION.finditer(json.dumps([tool.description, schema(tool)], ensure_ascii=False)):
        found.append(f"reads like an instruction: {m.group(0)!r}")
    hints = get_type_hints(tool.fn, include_extras=True)
    result = hints.get("return")
    if get_origin(result) is Annotated:
        result = get_args(result)[0]
    if not (inspect.isclass(result) and issubclass(result, BaseModel)):
        found.append("does not return a pydantic model")
    for name, field in arguments(tool).model_fields.items():
        if name.endswith(("_meters", "_metres", "_deg", "_km")) or name in (
            "latitude",
            "longitude",
            "lng",
            "radius",
        ):
            found.append(f"parameter {name!r} is not in the shared vocabulary")
        if isinstance(field.annotation, type) and issubclass(field.annotation, BaseModel):
            found.append(f"parameter {name!r} is a nested object")
    return found
