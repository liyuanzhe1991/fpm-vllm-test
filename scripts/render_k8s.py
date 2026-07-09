#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-spec", type=Path, required=True)
    parser.add_argument("--template", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    spec = json.loads(args.run_spec.read_text())
    topology = spec["topology"]
    candidate_label = re.sub(r"[^a-z0-9.-]+", "-", spec["candidate_id"].lower())[
        :63
    ].strip("-.")
    replacements = {
        "__RUN_ID__": spec["run_id"],
        "__NAMESPACE__": spec["cluster"]["namespace"],
        "__CAMPAIGN_ID__": spec["campaign_id"],
        "__CANDIDATE_LABEL__": candidate_label,
        "__STAGE__": spec["stage"],
        "__NODES__": str(topology["nodes"]),
        "__PULL_SECRET__": f"{spec['run_id']}-pull",
        "__CONFIGMAP__": f"{spec['run_id']}-code",
        "__IMAGE__": spec["image"],
        "__DYN_NAMESPACE__": f"fpm-{spec['run_id']}",
        "__GPUS_PER_NODE__": str(topology["gpus_per_node"]),
        "__MEMORY_GI__": str(spec["resources"]["pod_memory_request_gib"]),
        "__GPU_PRODUCT__": spec["cluster"]["gpu_product_label"],
        "__MODEL_CACHE_CLAIM__": spec["cluster"]["model_cache_claim"],
    }
    text = args.template.read_text()
    for source, target in replacements.items():
        text = text.replace(source, target)
    unresolved = sorted(set(re.findall(r"__[A-Z0-9_]+__", text)))
    if unresolved:
        raise ValueError(f"unresolved template placeholders: {unresolved}")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text)
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
