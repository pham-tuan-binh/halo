"""Fetch the browser viewer's libraries at pinned versions into ``<out>/vendor``: MuJoCo's WebAssembly build
(the same release as the simulator, so a compiled model saved here loads there), three.js, and marked (the
writeup page's Markdown).

    python abc-halo/space/web_vendor.py <out>     # standard library only; checks npm's sha512 of each tarball
"""

from __future__ import annotations

import base64
import hashlib
import io
import sys
import tarfile
import urllib.request
from pathlib import Path

#: (tarball URL, npm sha512 integrity, {file in the package: file under vendor/}).
PACKAGES = (
    (
        "https://registry.npmjs.org/@mujoco/mujoco/-/mujoco-3.8.1.tgz",
        "sha512-uIIUcdAHG48N2UBmL/iLuBoAxH1xbTs/HaJthQd5euLvk44p9ivJ5wCc+IsnqgstpCdmCZAgx2l1WGwFyxErTQ==",
        {
            "package/mujoco.js": "mujoco/mujoco.js",
            "package/mujoco.wasm": "mujoco/mujoco.wasm",
            "package/LICENSE": "mujoco/LICENSE",
        },
    ),
    (
        "https://registry.npmjs.org/three/-/three-0.170.0.tgz",
        "sha512-FQK+LEpYc0fBD+J8g6oSEyyNzjp+Q7Ks1C568WWaoMRLW+TkNNWmenWeGgJjV105Gd+p/2ql1ZcjYvNiPZBhuQ==",
        {
            "package/build/three.module.min.js": "three/three.module.min.js",
            "package/examples/jsm/controls/OrbitControls.js": "three/OrbitControls.js",
            "package/LICENSE": "three/LICENSE",
        },
    ),
    (
        "https://registry.npmjs.org/marked/-/marked-15.0.12.tgz",
        "sha512-8dD6FusOQSrpv9Z1rdNMdlSgQOIP880DHqnohobOmYLElGEqAL/JvxvuxZO16r4HtjTlfPRDC1hbvxC9dPN2nA==",
        {
            "package/lib/marked.esm.js": "marked/marked.esm.js",
            "package/LICENSE.md": "marked/LICENSE.md",
        },
    ),
)


def fetch(out: Path) -> None:
    for url, integrity, files in PACKAGES:
        blob = urllib.request.urlopen(url, timeout=120).read()
        digest = "sha512-" + base64.b64encode(hashlib.sha512(blob).digest()).decode()
        if digest != integrity:
            raise SystemExit(f"{url}: expected {integrity}, got {digest}")
        with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as tar:
            names = set(tar.getnames())
            for src, dst in files.items():
                if src not in names:
                    if "LICENSE" in src:
                        continue  # the package names its licence in package.json only
                    raise SystemExit(f"{url}: no {src}")
                target = out / "vendor" / dst
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(tar.extractfile(src).read())


if __name__ == "__main__":
    fetch(Path(sys.argv[1]))
