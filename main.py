"""Repository-root MOSS node entry point."""

from pathlib import Path

from dotenv import load_dotenv
from ghoshell_moss.core.blueprint.matrix import Matrix

from reachy_node.entrypoint import main


if __name__ == "__main__":
    load_dotenv(Path(__file__).with_name(".env"), override=False)
    Matrix.discover().run(main)
