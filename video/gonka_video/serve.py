"""python -m gonka_video.serve --model M --port P --host H [vLLM-Omni options]

Starts vLLM-Omni with the video node's routes and worker extension. It takes the command line that
MLNode builds for its model process, so MLNode can run it through MLNODE_VLLM_MODULE.
"""
import argparse
import sys


def main():
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--model", required=True)
    for name in ("--dtype", "--worker-extension-cls", "--scheduling-policy"):   # set by MLNode for LLM engines
        ap.add_argument(name)
    known, rest = ap.parse_known_args()

    from vllm_omni.entrypoints.openai import api_server

    from .routes import router
    api_server.router.include_router(router)

    sys.argv = ["vllm", "serve", known.model, "--omni",
                "--worker-extension-cls", "gonka_video.worker.VideoWorkerExtension", *rest]
    from vllm.entrypoints.cli.main import main as vllm_main
    vllm_main()


if __name__ == "__main__":
    main()
