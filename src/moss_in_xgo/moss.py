import asyncio
import logging

from ghoshell_moss.bridges.zmq_channel import ZMQChannelProvider

from xgochannel import XgoChannel
from xgolib import XGO

ADDRESS = "tcp://0.0.0.0:9528"

logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)

xgo = XGO("xgolite", verbose=False)


async def moss():
    chan = XgoChannel(xgo).as_channel()
    provider = ZMQChannelProvider(address=ADDRESS)
    provider._receive_interval_seconds = 3
    await provider.arun_until_closed(chan)


def main():
    asyncio.run(moss())

if __name__ == "__main__":
    main()
