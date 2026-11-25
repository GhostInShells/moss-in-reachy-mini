"""Keep the Matrix smoke node independent of optional system media libraries."""

import os
import asyncio

from ghoshell_moss.core.blueprint.matrix import Matrix
from ghoshell_moss.core.blueprint.channel_builder import new_channel


def make_root(*, simulated: bool, daemon_api=None):
    root = new_channel(name="reachy_mini", description="Reachy Mini body and speech")

    @root.build.command()
    async def status() -> str:
        """Report whether this Reachy Mini node uses real hardware or simulation."""
        if simulated:
            return "simulation (no hardware)"
        if daemon_api is None:
            return "hardware mode (daemon health not checked)"
        report = await asyncio.to_thread(daemon_api.status)
        if report is None:
            return "hardware unavailable: daemon did not respond"
        if report.get("state") != "running" or report.get("error"):
            return f"hardware unavailable: daemon state={report.get('state')}; error={report.get('error')}"
        return "hardware connected (daemon running)"

    return root


async def main(matrix: Matrix) -> None:
    if os.getenv("REACHY_NODE_SIMULATION") == "1":
        await matrix.provide_channel(make_root(simulated=True))
        return

    from reachy_node.runtime import main as run_hardware

    await run_hardware(matrix)
