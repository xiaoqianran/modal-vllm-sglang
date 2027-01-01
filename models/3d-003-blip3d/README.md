# BLIP-3D: image / multiview / text → 3D
Private research candidate, single PRO6000 1024-image/PBR acceptance passed; no deployed service. The final contiguous source directory is `3d-003-blip3d`; the previously tested internal service/cache identity is retained. Use the official [Salesforce sampler](https://github.com/SalesforceAIResearch/BLIP-3D/tree/11c74fd38a1370fd15e35e29cda133c8564d1c40) and [immutable checkpoints](https://huggingface.co/weikaih/BLIP-3D/tree/2a21f833fbb6f2e7f19ec4e885f48475eb5a86ed). No vLLM/SGLang server and no duplicated ComfyUI model. A future node can call the same adapter. No public endpoint, upload or production deployment.

| Profile | Towers beyond SS + shape512 | Download from empty cache |
|---|---|---:|
| 512 geometry | none | 17.64 GiB |
| 512 PBR | texture512 | 25.80 GiB |
| 1024 v1.1 geometry | shape1024 | 20.10 GiB |
| 1024 v1.1 PBR | shape1024 + texture1024 | 22.65 GiB |

Exact payload lengths and immutable Git/LFS identities for five sources are in `weights.lock.json`. These sizes are **not** peak RAM/VRAM. The v1.1 HR files are smaller than the older 512 texture checkpoint. Input can be one text string, one image, or 2–4 distinct images of one object. Use ordered views with a clean subject and overlapping structure. Text is an alternative to images, not an extra caption. Default 1024 PBR uses upstream presets, with 1024 geometry lattice and 2048² baked maps (not a “4K mesh”). Geometry mode emits only shape.glb equivalent, skips material diffusion and the UV/PBR bake; upstream unconditionally initializes both decoder modules.

## Dependency and rights gates

* Model and Salesforce code: CC BY-NC 4.0. Private, noncommercial research only. No public materials or export into commercial assets. [Policy](https://github.com/SalesforceAIResearch/BLIP-3D/blob/11c74fd38a1370fd15e35e29cda133c8564d1c40/LICENSE.txt). The official [DINOv3 checkpoint](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m) requires separately approved access/terms. The downloader ONLY contacts Meta's official gated DINO repository, never a mirror; the four file hashes (config, preprocessing, license and weights) match the upstream hard-coded mirror. Only local aliases are created. Qwen3-VL-2B-Instruct, TRELLIS-image-large SS decoder, TRELLIS.2 shape/tex decoders stay separately pinned. Do not use --confirm-dino-rights until the workspace's HF identity is authorized. Do not share secrets between the CPU downloader and GPU worker.
* Dedicated Linux AMD64 CPython 3.11 / torch 2.10.0+cu130 / torchvision 0.25.0 / SM120. Official torch 2.6.0+cu124 training env is **not** assumed to support this card. Five SHA256-pinned ABI-specific wheels (FA2/FlexGEMM/CuMesh/o-voxel/nvdiffrast), no mixing cu124 libraries, no Sage or training/DeepSpeed. Layers install binary-only with constraints, fail closed on missing wheels. Pinned TRELLIS.2 commit + official BLIP patch; keep precompiled o_voxel binary but replace the Python postprocess implementation with the pinned transparency fix.
* GPU runs offline; source/C++ extension builds refused. Shape-specific Triton and CUDA driver compilation can still take time on first use. Persistent Triton cache is namespaced by code/SM/ABI. Keep original model precision (mixed BF16/FP32, FP16 decoder checkpoints); no blanket cast or step reduction. For the same input/profile, optional --repeat 2 reuses the pipeline **inside one bounded call** to measure cold/warm times. Not a permanently running server. Sequential requests from independent CLI invocations should not be assumed warm.

## Terra acceptance (PowerShell from repository root)

Use the repository Python with its Modal CLI and verified workspace profile. Local plans are free. `$inputFile` is Terra's original test fixture (SHA256 1e284ff23629428940c5095cac4dbe8ffa161f748e3c71ecddf6984e01728535). For other machines supply an available fixture. Replace $py with the actual project interpreter. Do not reuse run IDs or receipts across workspaces, inputs, code changes or profiles.

```powershell
$py = '.\.venv\Scripts\python.exe'
$entry = 'models/3d-003-blip3d/acceptance.py'
$inputFile = 'D:\tmp\model3d-acceptance-0101\robot-reference.png'
$base = @('--image',$inputFile,'--resolution','1024','--material','pbr','--seed','42')
& $py $entry @base
# Only AFTER paid CPU+GPU and license/access gates have been approved:
$auth = @('--profile','yuqueaaa','--workspace','yuqueaaa','--environment','main','--private-research','--confirm-dino-rights','--execute')
& $py $entry @base @auth --phase download --run-id b01-files --output outputs/blip3d/b01-files.json
if ($LASTEXITCODE) { throw 'Download gate failed; stop here' }
& $py $entry @base @auth --phase cpu --run-id b01-cpu --output outputs/blip3d/b01-cpu.json
if ($LASTEXITCODE) { throw 'CPU weight / ABI audit failed; do not start GPU' }
& $py $entry @base @auth --phase gpu --run-id b01-gpu --cpu-receipt outputs/blip3d/b01-cpu.json --output outputs/blip3d/b01-gpu.json
if ($LASTEXITCODE) { throw 'Do not retry automatically. Reconcile exact App ID first.' }
```

Additional free examples: `--text "a red wooden chair" --resolution 512 --material geometry` or `--image front.png left.png right.png --resolution 1024 --material pbr`. Min/request/maximum input limits are enforced before Modal import; do not use the benchmark table's seconds as a runtime promise.

## Cost, verification & observability

* Global compute placement (no region). One private foreground ephemeral app: one PRO 6000 maximum, zero warm floor/buffer, no automatic retries, startup timeout 240 s, function timeout 900 s **including a requested warm repeat**, scaledown window 2 s. No sleep sandbox, no second GPU. At an illustrative $3.39/GPU-hour, 1140 GPU-seconds ≈ $1.07, **not a hard billing cap** (startup/teardown, CPU, RAM, storage and image build billed separately). Fresh shared cache V2 storage for 1024 PBR ≈22.65 GiB. CPU audit 4 cores/4 GiB ≤20 min after build; download uses the shared modal-benchmark coordinator/two writers, with distinct ephemeral IDs. Measure CPU/build/download cost separately; actual first build time is unknown. A refused wheel or gated download is a reason to stop, not to switch sources/GPUs.
* CPU checks every selected LFS SHA256 or Git blob digest and exact size; GPU requires matching receipt/fingerprint. On failure/timeout cancel with terminate_containers, stop only the exact App ID, re-read account App state + scoped container list; failure to confirm release is an error. Output locally downloaded **after** release with SHA256 verification. SDK/CLI or operator disconnection can interrupt cleanup; use printed APP_ID with `modal app stop <id> --yes` and `modal container list --app-id <id> --json`, never stop account-wide.
* CUDA synchronized load, conditioning+sampling, decode, mesh/UV/bake/GLB aggregate, QA and transfer/commit measured; cold remote wall time separate. NVML sampled at 200 ms + PyTorch allocator peaks; no invented per-operator timings. GLB readback checks triangles, finite indexed coordinates, nonzero-area geometry and decodable embedded base color + metallic/roughness maps with UVs for PBR. This is **not** a watertightness, rigging, collision, visual quality, or leaderboard acceptance. Inspect an orbit render manually before any production decision.
* Tested **locally**: all four free plans, sample fixture identity, input/GLB contract, native API routing, cleanup/receipt gates, official submodule patch against raw Linux-equivalent source, local Modal SDK graph construction. The 1024 image/PBR path has since passed Linux SM120 GPU acceptance, with SHA-matched GLB readback. See [measured results](../../docs/3d-acceptance-20270101.md). 512, text, multiview and warm repeat were not run in this acceptance.
