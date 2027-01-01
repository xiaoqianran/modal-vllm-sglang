# Mesh refinement acceptance

Two independent candidates, not active public endpoints. No weight data lives in git. The CPU step resolves only the manifest's files, verifies their SHA-256 and stores them in the shared Hugging Face cache on Volume V2 `model-store`. The GPU phase is offline and requires a passing CPU receipt for exactly the same adapter, Modal image, input bytes, environment and workspace. One GPU/call, no retries, no idle pool or fallback, no automatic post-failure retry. Execution timeout is 900s, startup timeout is 240s; **not a hard dollar ceiling**. Image build time and Volume charges are separate.

## Operator: from the repository root (PC2, PowerShell)

1. Choose one authorized profile/workspace and verified input pair (same object, same forward/up, glTF Y-up for GLB; PLY uses the provided frame, no implicit conversion). Example: use the upstream UltraShape `inputs/image/1.png` and `inputs/coarse_mesh/1.glb` from the pinned code checkout or your own matched assets. Do not use arbitrary mismatched files. Local dependencies for checking the inputs are trimesh, scipy, numpy and Pillow (optional for other workflows and their ordinary tests; run the refiner geometry tests in this environment). Use a new receipt directory for each test. `uv run --no-project --with "modal[api-proxy-support]==1.7.1" --with modal-benchmark==1.6.0 --with trimesh==4.4.7 --with numpy==1.26.4 --with scipy --with pillow --python 3.12 python` can substitute for `python` below.
2. Inspect with no network/Modal call:
```powershell
$model = 'hi3d' # or ultrashape, independently
python -m runtime.refiners3d.cli $model
$pair = @('--image','object.png','--mesh','object.glb')
python -m runtime.refiners3d.cli $model @pair
```
3. **After** approval of account, storage, licensed placement and cost:
```powershell
$account = @('--profile','yuqueaaa','--workspace','yuqueaaa','--environment','main')
$opt = @('--execute','--private-research-license-reviewed')
python -m runtime.refiners3d.cli $model @pair @account @opt --phase cpu --out "$model-cpu.json"
if ($LASTEXITCODE -ne 0) { throw 'CPU/weight gate failed; do not allocate GPU' }
python -m runtime.refiners3d.cli $model @pair @account @opt --phase gpu --gate "$model-cpu.json" --out "$model-gpu.json"
if ($LASTEXITCODE -ne 0) { throw 'Stop. Inspect only this APP_ID and confirm no live containers.' }
```
4. Check the GLB/PLY, SHA and receipt. The client checks the transfer dependency before any GPU allocation, then persists `<output>.remote.json` after server success and verified release but before downloading. If local readback fails, keep that receipt and recover the same artifact paths under `/inference/model-results/mesh-refiners/<run_id>/`; do not repeat inference. Since these safety corrections change the adapter fingerprint, a later test needs a fresh CPU gate. The previous GPU evidence remains tied to its original source commit. If client interruption hard-killed the process or cleanup RPC failed, use the printed APP_ID: `modal app stop <APP_ID> --yes --profile yuqueaaa --env main`, then `modal container list --app-id <APP_ID> --json --profile yuqueaaa --env main` must be `[]`. Do not stop unrelated apps. Results include per-process PyTorch allocation/reservation (not NVML whole-card VRAM); shared CPU surface processing is counted in refine time. This is a one-shot smoke, not a warm latency benchmark.

Hi3D reuses the baseline WanGP source and exact prebuilt torch/FlashAttention/WGPKernels ABI. UltraShape's official torch/cu121 setup predates SM120: use an isolated CUDA 13.0.2 devel image, SM120 Torch/FlashAttention wheels; cubvh is the missing native extension, compiled in the CPU image layer with explicit GCC/G++ and `TORCH_CUDA_ARCH_LIST=12.0`. First-use runtime kernels may still JIT; image precompilation does not prove real GPU compatibility. The single-card UltraShape 1024 refinement passed at cf6501e with GLB/PLY independently recovered and hash-verified; Hi3D failed at the native attention context and its c412e08 repair has only offline regression evidence. See [measured status](../../docs/3d-acceptance-20270101.md). Never add training-only checkpoints or unstable quantization to shorten acceptance.
