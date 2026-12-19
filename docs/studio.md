# Modal Studio

Start the local Vue Studio with `python run.py studio`. It listens on
`127.0.0.1:18765` by default and opens the browser. Use `--port` to change
the port or `--no-browser` to skip opening a tab. Opening the Studio reads
local records. Submitting a task or choosing **同步任务** starts local
scheduling. A scene can have one local scheduler at a time across Studio
and the CLI worker. Restarting Studio restores the last viewed task from
local status without starting its scheduler.

Wait for the Studio to indicate that it is safe to close. For a batch,
every unfinished item needs evidence that its remaining cloud work can
continue independently. HF delivery also needs a durable V3 delivery intent
or a verified archive. Tasks requesting a local copy wait for local
collection. If acceptance is uncertain, use **同步任务** to check
existing records. If an existing remote DAG controller has terminated,
choose **恢复云端执行** to request guarded recovery. A blocked HF archive
needs attention even when local scheduling can stop. See
[Runtime Reliability Design](runtime-reliability-design.md).

The standalone gallery entry is `outputs/index.html`. The Vue application
contains the gallery and task monitor, with shared controls and a media
viewer. The worker publishes task data for this frontend.
Historical thumbnail references can be stored in
`outputs/.runtime/studio-history-media.json` under an `assets` array.
## Build and preview

```powershell
cd frontend
npm ci
npm run build
cd ..
uv run python -m orchestration.studio
```

Open `outputs/index.html` directly. The bundled template under
`orchestration/studio_dist/index.html` is generated with Vite's single-file
plugin. End users do not need Node.js. Source changes require rebuilding the template. The gallery never embeds
image bytes as Base64. It references verified HF previews, showing a placeholder when a remote preview is unavailable until the user requests the original. Local images that have not yet
been migrated are referenced by their relative file path.

The existing monitor writer updates the lightweight local
`outputs/.runtime/studio-catalog.js` on its normal refresh interval. New assets
and tasks appear in Studio; the selected task reads its existing detailed feed.
The gallery requests verified previews first. A missing or failed remote preview shows a placeholder; the user can opt in to remote originals or explicitly open the original in the viewer. No image payload is copied into the HTML. The live polling loop never downloads or encodes media.
Historical migration receipts are preferred only when their original hash and
size match the task's local artifact record. The original media and task records
are not deleted by the Studio builder.


## Frontend reliability

Atelier retains its editable draft across navigation and reloads using browser-local
storage. An unconfirmed submission stores the exact Task JSON and validated plan
hash separately from the editable draft. A timeout is not proof of failed
registration: reconcile the existing task identity or explicitly retry the same
definition; no automatic retry of a side-effecting request is performed.
Online monitor detail uses GET /api/tasks/<name>/monitor, the JSON form of the
same published snapshot used by offline feeds. Both update the shared snapshot
through the same timestamp guard; settled detail no longer polls automatically.
HTTP requests have bounded timeouts and read requests can be cancelled.

The HF directory browser reads the current visible album page, at most eight
albums per batch and four concurrent detail requests. All-media and Explore
can explicitly load more albums. Counts, media search, and sorting reflect
loaded albums only. Failed refreshes retain prior verified assets. This uses
the existing native work directories without introducing a global catalog.


## Video creation and archived references

The existing image_workflows wire key now contains compatible single-step image
and video workflows. Each operation advertises validated native canvases, input
fields with byte limits, seed support and supported task-level controls. Pika
uses pika-t2va for text-to-video and pika-fl2va for first/last-frame video.
480p supports five native aspect ratios; 768p supports landscape 16:9.
The current model contract permits 5–15 integer seconds (default 5).
The Studio exports ordinary Task JSON, not a new execution protocol.

Choose an input slot before selecting a reference from the loaded collection.
A native HF work image can be prepared explicitly using the authenticated local
POST /api/works/<work-id>/input with its asset ID and required input field.
The server resolves only the canonical original within the configured bucket.
An existing verified Volume receipt is reused or restored if absent; when no
receipt is available, the exact archived bytes are bounded, decoded and hashed.
A content-addressed reference in the existing workflow-inputs/preview-originals
namespace prevents duplicate uploads. This is a protected reusable cache, not a
new permanent local file collection or a managed transient workflow input.
The preparation may transfer original bytes between HF, the local process and
Modal Volume; it never starts GPU inference. Unknown-receipt assets may need to
be read again to calculate their digest. Old non-native gallery entries still
need an existing valid Volume reference. No arbitrary URL is accepted.
Image editing allows at most 64 MiB per original; video frame inputs allow
20 MiB per frame. Imported frame compatibility at inference time still depends
on the model; UI validation is not GPU verification.
