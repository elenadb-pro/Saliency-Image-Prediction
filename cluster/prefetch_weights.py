"""Download the pretrained backbone weights once, so batch jobs never depend on internet access.

With `model.pretrained: true`, the first time a backbone is built its ImageNet weights are downloaded
into the cache under your home directory. Run this once (setup_env.sh does it for you), from the project
root, inside the virtualenv:

    python cluster/prefetch_weights.py                    # the default backbone of every model (resnet34, pvt_v2_b0, vgg16)
    python cluster/prefetch_weights.py resnet18 resnet50  # ...plus any other timm backbones you plan to use
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import timm

from src.model import MODEL_DEFAULTS

backbones = sorted({d["backbone"] for d in MODEL_DEFAULTS.values() if d["backbone"]} | set(sys.argv[1:]))

failed = 0
for name in backbones:
    try:
        timm.create_model(name, pretrained=True, features_only=True)
        print(f"[ok]   {name}")
    except Exception as e:  # keep going so one failure doesn't hide the others
        failed += 1
        print(f"[FAIL] {name}: {type(e).__name__}: {e}")

if failed:
    sys.exit(f"{failed} backbone(s) could not be downloaded - if this is a network error, the node has no "
             "internet access; ask the helpdesk or copy the weights into ~/.cache by hand.")
print("All pretrained weights are cached.")
