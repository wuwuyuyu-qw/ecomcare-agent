"""Run the isolated 80-query benchmark; online mode incurs provider charges."""
import argparse
import asyncio
import json
import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.evaluation.rag_ablation import markdown, run_offline_ablation, run_online_ablation


async def _online(collection):
    from app.core import embeddings, rerank
    try:
        return await run_online_ablation(collection)
    finally:
        await asyncio.gather(embeddings.close_client(), rerank.close_client())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("offline", "online"), default="offline")
    parser.add_argument("--collection")
    parser.add_argument("--fixed-rrf", action="store_true", help="offline: reproduce original fixed threshold")
    parser.add_argument("--output-json", type=Path)
    args = parser.parse_args()
    if args.mode == "online":
        if not args.collection:
            parser.error("online mode requires --collection")
        result = asyncio.run(_online(args.collection))
    else:
        result = run_offline_ablation(calibrate_rrf=not args.fixed_rrf)
    print(markdown(result))
    if args.output_json:
        args.output_json.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
