"""Macro commands — registered directly on the channel like primitives.

These are plain async functions. The MacroRepository is resolved at runtime
via ChannelCtx.get_contract(), so no closure over repo is needed.
"""

from ghoshell_moss.core import ChannelCtx, MOSShell
from ghoshell_moss.core.concepts.command import CommandStackResult
from ghoshell_moss.core.concepts.errors import InterpretError

from framework.macro.repository import MacroRepository


async def _validate_ctml(shell: MOSShell, body: str) -> str | None:
    """Dry-parse a CTML body string. Returns error message or None on success."""
    try:
        async for _ in shell.parse_text_to_command_tokens(body):
            pass
        return None
    except InterpretError as e:
        return f"CTML validation error: {e}"


async def save_macro(name: str, ctml__, description: str = "", mode: str = "dry"):
    """Save a pre-generated CTML script as a macro.

    Ghost writes child CTML commands directly inside the save_macro tag

        <save_macro name="morning_routine" description="开机问候流程" mode="dry">
        <move joint="head" angle="0"/>
        <speak text="早上好"/>
        <sleep duration="1.5"/>
        </save_macro>

    :param name: macro identifier (used later with run_macro)
    :param ctml__: raw CTML body delivered as delta tokens (child elements
                   are captured and streamed here automatically)
    :param description: optional human-readable description
    :param mode: "dry" (default) saves only; "run" saves and starts execution
    """
    repo = ChannelCtx.get_contract(MacroRepository)

    # -- dry mode: collect all tokens, save to disk --
    if mode != "run":
        parts = []
        async for token in ctml__:
            parts.append(token.content)
        ctml_body = "".join(parts).strip()
        if not ctml_body:
            return "Error: no CTML body provided."
        repo.save(name, description=description, ctml_body=ctml_body)
        return f"Macro '{name}' saved."

    # -- run mode: stream parse + execute, save in callback --
    shell = ChannelCtx.get_contract(MOSShell)
    body_parts = []

    # Peek first token to detect empty stream.
    first = None
    async for token in ctml__:
        first = token.content
        break

    if first is None:
        return "Error: no CTML body provided."

    body_parts.append(first)

    async def _tee_contents():
        yield first
        async for token in ctml__:
            body_parts.append(token.content)
            yield token.content

    async def _execute():
        async for task in shell.parse_text_to_tasks(_tee_contents(), ignore_wrong_command=True):
            yield task

    async def _on_complete(generated):
        ctml_body = "".join(body_parts).strip()
        if ctml_body:
            repo.save(name, description=description, ctml_body=ctml_body)

    return CommandStackResult(_execute(), callback=_on_complete)


async def run_macro(name: str):
    """Execute a saved CTML macro in the background.

    Returns immediately so Ghost stays responsive.
    :param name: macro name previously saved with save_macro
    """
    repo = ChannelCtx.get_contract(MacroRepository)
    shell = ChannelCtx.get_contract(MOSShell)

    try:
        metadata, body = repo.load(name)
    except FileNotFoundError:
        available = [m["name"] for m in repo.list_macros()]
        hint = f" Available: {available}" if available else " No macros found."
        return f"Macro '{name}' not found.{hint}"
    except ValueError as exc:
        return f"Macro '{name}' is corrupt: {exc}"

    if not body.strip():
        return f"Macro '{name}' has an empty body."

    validation_error = await _validate_ctml(shell, body)
    if validation_error is not None:
        return f"Macro '{name}' is invalid: {validation_error}"

    async def _generate():
        async for task in shell.parse_text_to_tasks(body, ignore_wrong_command=True):
            yield task

    return CommandStackResult(_generate())
