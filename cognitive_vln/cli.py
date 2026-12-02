"""Command-line entry point for the persistent navigation pipeline."""
import sys

from .pipeline.cli import main as pipeline_main


def main():
    args = sys.argv[1:]
    return pipeline_main(args[1:] if args[:1] == ["pipeline"] else args)


if __name__ == "__main__":
    main()
