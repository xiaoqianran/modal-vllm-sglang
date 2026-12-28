"""Hash-pinned experimental SASH wheel recipe; no deployment side effects."""
from runtime.config.model_spec import validate

PORTABLE = r"""python -c 'import tomllib; from pathlib import Path; from packaging.requirements import Requirement; r=tomllib.loads(Path("/opt/lumine2/server/pyproject.toml").read_text())["project"]["dependencies"]; skip={"flash-attn","causal-conv1d"}; assert skip <= {Requirement(x).name for x in r}; Path("/tmp/lumine-portable-requirements.txt").write_text("\n".join(x for x in r if Requirement(x).name not in skip)+"\n")' && uv pip install --system --only-binary :all: -r /tmp/lumine-portable-requirements.txt && uv pip install --system --no-deps --no-build-isolation -e /opt/lumine2/server"""
WHEELS = (
    ("https://github.com/mjun0812/flash-attention-prebuild-wheels/releases/download/v0.9.17/flash_attn-2.8.3%2Bcu130torch2.12-cp313-cp313-linux_x86_64.whl",
     "flash_attn-2.8.3+cu130torch2.12-cp313-cp313-linux_x86_64.whl",
     "65396c44e7e4ad10d7a427eccdd7ddaca6ea3dde148dd5ea5cac15a00bc089ae"),
    ("https://wheels.astral.sh/artifacts/c1c555dde821b7aa5be4b8a766093cbcda6d54e088986803d8da83d008606421/causal_conv1d-1.6.2.post1+cu.13.0.torch.2.12-cp313-cp313-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl",
     "causal_conv1d-1.6.2.post1+cu.13.0.torch.2.12-cp313-cp313-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl",
     "c1c555dde821b7aa5be4b8a766093cbcda6d54e088986803d8da83d008606421"),
)

def wheel_spec(spec):
    """Use unchanged upstream, torch and model pins; only replace kernel packaging."""
    import copy
    import shlex
    out = copy.deepcopy(spec)
    if out.get('python_version') != '3.13' or out.get('image') != 'nvidia/cuda@sha256:0eee3094c71518ad31d011a594ae6ed6de72959ee07e318cb31cffe71690e90c':
        raise ValueError('CUDA/Python image pin changed; re-audit the wheel recipe before use')
    base = out["build_commands"][:3]
    if len(base) != 3 or "torch==2.12.0" not in base[-1] or "0faaf2ad8dc688fd5b193726e64d4433900103c0" not in base[-2]:
        raise ValueError("SASH pin changed; re-audit the wheel recipe before use")
    commands = base + [PORTABLE]
    for url, filename, digest in WHEELS:
        path = "/tmp/" + filename
        commands.append(f"set -eu; curl --fail --location --silent --show-error --max-time 180 {shlex.quote(url)} -o {shlex.quote(path)}; "
                        f"printf '%s  %s\\n' {digest} {shlex.quote(path)} | sha256sum -c -; "
                        f"uv pip install --system --no-deps {shlex.quote(path)}; rm {shlex.quote(path)}")
    commands.append("python -m sash.check_install --imports-only")
    out["build_commands"] = commands
    out["env"].pop("ATTENTION_BACKEND", None)
    out["env"].update(CC="/usr/bin/gcc", CXX="/usr/bin/g++", CUDAHOSTCXX="/usr/bin/g++", CUDA_HOME="/usr/local/cuda")
    return validate(out)
