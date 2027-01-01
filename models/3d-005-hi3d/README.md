# Hi3D v1.0 – geometry refiner (candidate, not a deployed service)

A matching coarse mesh and transparent RGBA object image are **both required**. Uses the
real native `model_factory.refine_mesh` in the repository's pinned [WanGP](https://github.com/deepbeepmeep/WanGP/tree/2f8de1aa48df28b53c6e7b0a775895307c83e584/models/hi3d),
not an invented ComfyUI node or a change to existing Direct3D. Three passes through 512/1024/1536, 25 steps per pass, the 512 and 1024 BF16 DiTs and shipped encoder/VAE precision. WanGP preserves the input coordinate frame internally; GLB and PLY have geometry only. To texture the mesh use the existing SUPRA-Tex route separately, with no inherited materials implied.

`python -m runtime.refiners3d.cli hi3d` prints the offline plan. See [shared acceptance instructions](../../runtime/refiners3d/README.md). [Upstream Hi3D](https://github.com/hi3d-official/Hi3Dv1.0/blob/13657ad09afaa92e350b461a1cd66399e44a59c4/LICENSE) and WanGP have separate license terms; this private run grants no commercial or redistribution rights. CPU accepted 2027-01-01: pinned assets, checksums and imports. First GPU acceptance terminated on missing native MMGP attention context; fixed by using the WanGP scoped attention_shared_state(default_attention="sdpa") (same baseline as the existing native WanGP runner). No post-fix GPU test claimed.
