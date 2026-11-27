import argparse

from src.api.server import serve

parser = argparse.ArgumentParser(description="FlowForge web API")
parser.add_argument("--host", default="127.0.0.1")
parser.add_argument("--port", type=int, default=5050)
args = parser.parse_args()
serve(args.host, args.port)
