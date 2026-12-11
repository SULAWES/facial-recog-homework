"""Install the pinned pipeline with its unused fastai wildcard import removed."""

import hashlib
import sysconfig
from pathlib import Path

assets = Path("/root/autodl-tmp/geoanon")
source = (assets / "Face-Adapter/face_adapter_pipline.py").read_bytes()
if (
    hashlib.sha256(source).hexdigest()
    != "4360da7592c8c42b3413a8b94aa4ecd285a8853aad2ceaa8525c25ad68e0a163"
):
    raise ValueError("Unexpected Face-Adapter pipeline source")
source = source.replace(b"from fastai.basics import *", b"")
Path(sysconfig.get_path("purelib"), "geoanon_native_pipeline.py").write_bytes(source)
