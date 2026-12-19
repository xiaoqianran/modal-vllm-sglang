# HF work delivery

New HF and dual-delivery image/video plans freeze the UTC+8 calendar date at
plan creation. A plan named sunset might publish these sibling files under
`2026/1219/sunset--0123456789abcdef/`.

- `metadata.json` contains the immutable public task definition, including jobs.
- `prompts.md` is generated when jobs have nonempty text prompts.
- `001.image.webp` and `002.video.mp4` use item and step identifiers.
- Optional previews and posters use suffixes like `.poster.webp`.

The suffix on the directory is the first 16 hex characters of the plan intent
digest. Media verification still uses full SHA-256. Studio discovers metadata
under year roots and also lists historical `works/` directories. A project
may be partially delivered. There is no shared mutable daily index.
Keep plan.json when resuming an existing scene to preserve its original layout.
Update the submitting client and Modal delivery workers together before using
new work IDs. Existing objects are not moved by this change.

## Optional single-file archive

This CLI is **opt-in** and never modifies existing `outputs/` files. Task-level automatic delivery is described separately. No Modal/GPU calls are made by this CLI.

## Main flow

`ArchivePipeline.run()` executes: **prepare_media → provider.upload → provider.verify → describe → write_record**.

- `runtime/archive/pipeline.py`: readable main flow and replaceable provider interface
- `runtime/archive/operations.py`: local compression, hashing, and JSON record
- `runtime/archive/huggingface.py`: official HF Bucket API adapter
- `tools/archive_to_hf.py`: manual, standalone command

## Test and preview (no network)

```powershell
uv run --with pytest python -m pytest tests/test_archive_hf.py -q

uv run python -m tools.archive_to_hf "outputs/<task-name>/001_image.png" --project demo
```

The default Public Bucket is `seachen/modal-vllm-sglang-assets`; `--bucket owner/name` overrides it. The second command is a **dry run** unless `--upload` is supplied. Use a real media path.

## Upload explicitly

Create a **Public** Storage Bucket and configure your HF write token through a process secret/environment variable. Do not commit it.

```powershell
uv run python -m tools.archive_to_hf "outputs/<task-name>/001_image.png" --project demo --upload --verify sha256 --manifest archive-record.json
```

- `--compression none` disables recompression.
- `--compression adaptive_lossless` (default) tries lossless WebP for eligible 8-bit RGB/RGBA PNG files; retains the original unless at least 5% smaller.
- JPEG and MP4 are not recompressed.
- This CLI is manual (only `--upload` sends files); Task-level automatic delivery is configured separately. Existing `outputs/` files are never modified or deleted.
- `--verify size` checks remote size. `--verify sha256` streams the public uploaded object to compare the full digest without writing a temporary copy.
- A manifest is written **only when `--manifest` is provided**.
- This CLI only archives one file; Task-level automatic delivery has a separate CPU worker adapter. Neither path deletes Modal Volume sources.
- Uploaded paths incorporate the SHA256 of the stored bytes; uploading the same bytes again uses the same remote path. Concurrent/multiple writers and remote overwrite policies will require an additional integration review.

HF official API: https://huggingface.co/docs/huggingface_hub/guides/buckets

Automatic Task delivery (`local`, `huggingface`, `both`) is documented in [delivery-policy.md](delivery-policy.md).

Legacy receipts can be migrated without deleting old URLs using `python -m tools.migrate_hf_asset receipt.json --copy` (omit `--copy` for dry run). A read-only inventory is available via `python -m tools.audit_hf_assets receipt1.json receipt2.json`; untracked assets must not be treated as safe to delete.

## Historical migration on Modal

From the repository root, use the CPU migration app with the existing
`huggingface-secret` (HF write permission). The default command produces a
local JSON plan without writing any Bucket objects.

```powershell
uv run modal run -m tools.migrate_hf_daily
uv run modal run -m tools.migrate_hf_daily --prefix 2026/1128/ --apply
uv run modal run -m tools.migrate_hf_daily --apply
```

The report includes the source-to-target paths, per-group status, logical bytes,
unmapped and retained old paths, and validation warnings. Repeat the same
command to resume: existing destinations must match source Xet identity and
size. Native legacy works use their task upload date (UTC+8), preserve the
existing task definition, publish sibling media and previews/posters, and
publish metadata last. Older hash-addressed media use an existing Studio
manifest when available, with unassigned files grouped by original upload date.
Imported legacy collections have a separate manifest schema and are browsable
on HF; they are not executable Studio works.

The migration uses server-side HF copies, verifies media using Xet identity
and size, and verifies newly generated metadata with SHA-256. Xet hash is not
SHA-256. Pause old writers during migration to avoid concurrent changes.
`sprint3d/`, unreferenced derivatives, indexes, and old manifests remain in
place, as do all originals. Do not delete legacy paths until downstream
references have been updated and the migration has been independently reviewed.
Native old and copied new works may both appear in Studio during the transition.
No GPUs or inference are used.

## Finalize a verified migration

After the Modal report is complete, independently preview cleanup:

```powershell
uv run python -m tools.finalize_hf_daily .runtime/hf-daily-migration-report.json
uv run python -m tools.finalize_hf_daily .runtime/hf-daily-migration-report.json --apply
```

The finalizer verifies current source/destination Xet identities and sizes,
checks native task definitions and job completeness, publishes and SHA-256
verifies migration-aliases.json, then removes only verified old source objects.
Incomplete works are retained. The updated Studio resolves old work identities
and media URLs through that mapping. Immutable execution receipts are kept as
historical evidence. External direct HF links and unchanged old clients do not
receive HTTP redirects; regenerate old standalone galleries or update clients
before relying on legacy links. The independent sprint3d namespace and
technical indexes remain outside this cleanup.
