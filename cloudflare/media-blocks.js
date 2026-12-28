// Forward one short-lived Modal block capability. Never log or cache it.
addEventListener("fetch", event => event.respondWith(relay(event.request).catch(() => new Response(null, {status: 502}))))

async function relay(request) {
  if (request.method !== "POST" || new URL(request.url).pathname !== "/block")
    return new Response(null, {status: 404})
  const size = Number(request.headers.get("content-length"))
  if (!(size >= 100 && size <= 2048)) return new Response(null, {status: 400})
  const token = await request.text()
  if (!/^[A-Za-z0-9_-]{100,2048}$/.test(token)) return new Response(null, {status: 400})
  const res = await fetch("https://clobber.modal-storage.com/2/block/" + token,
    {redirect: "manual", headers: {"Accept-Encoding": "identity", "Cache-Control": "no-store"}})
  const digest = res.headers.get("Repr-Digest")
  if (res.status !== 200 || !digest) return new Response(null, {status: 502})
  return new Response(res.body, {headers: {
    "Cache-Control": "private, no-store, no-transform", "Content-Type": "application/octet-stream",
    "Repr-Digest": digest, "X-Content-Type-Options": "nosniff"
  }})
}
