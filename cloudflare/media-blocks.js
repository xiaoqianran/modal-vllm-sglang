addEventListener("fetch", event => event.respondWith(
  relay(event).catch(() => new Response(null, {status: 502}))))

async function relay(event) {
  const request = event.request
  const start = Date.now()
  if (request.method !== "POST" || new URL(request.url).pathname !== "/block")
    return new Response(null, {status: 404})
  const size = Number(request.headers.get("content-length"))
  if (!(size >= 100 && size <= 2048)) return new Response(null, {status: 400})
  const token = await request.text()
  if (!/^[A-Za-z0-9_-]{100,2048}$/.test(token)) return new Response(null, {status: 400})
  const key = request.headers.get("X-Media-Block")
  const range = request.headers.get("Range")
  if (range && !key) return new Response(null, {status: 403})
  const headers = new Headers({"Cache-Control": "private, no-store, no-transform",
    "Content-Type": "application/octet-stream", "X-Content-Type-Options": "nosniff",
    "X-Media-Colo": request.cf?.colo || "unknown"})
  if (key) {
    const auth = request.headers.get("Authorization") || ""
    const hash = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(auth.slice(7)))
    const hex = Array.from(new Uint8Array(hash), b => b.toString(16).padStart(2, "0")).join("")
    if (!auth.startsWith("Bearer ") || hex !== AUTH_SHA256 || !/^[a-f0-9]{64}-[0-9]{1,9}$/.test(key))
      return new Response(null, {status: 403})
    let slice
    if (range) {
      const m = /^bytes=(\d{1,8})-(\d{1,8})$/.exec(range)
      if (!m || +m[2] < +m[1] || +m[2] >= 8388608)
        return new Response(null, {status: 416})
      slice = {offset: +m[1], length: +m[2] - +m[1] + 1}
    }
    const hit = await MEDIA.get(key, slice ? {range: slice} : {})
    if (slice && !hit) return new Response(null, {status: 409})
    if (hit) {
      headers.set("Repr-Digest", hit.customMetadata.digest)
      headers.set("X-Media-Cache", "hit")
      headers.set("Server-Timing", "r2;dur=" + (Date.now()-start))
      if (slice) {
        const end = slice.offset + slice.length - 1
        if (end >= hit.size) return new Response(null, {status: 416})
        headers.set("Content-Range", "bytes " + slice.offset + "-" + end + "/" + hit.size)
        return new Response(hit.body, {headers, status: 206})
      }
      return new Response(hit.body, {headers})
    }
  }
  const origin = Date.now()
  const res = await fetch("https://clobber.modal-storage.com/2/block/" + token,
    {redirect: "manual", headers: {"Accept-Encoding": "identity", "Cache-Control": "no-store"}})
  const digest = res.headers.get("Repr-Digest")
  if (res.status !== 200 || !digest) return new Response(null, {status: 502})
  headers.set("Server-Timing", "origin;dur=" + (Date.now()-origin))
  headers.set("Repr-Digest", digest)
  if (key) {
    const copy = res.clone()
    event.waitUntil(copy.arrayBuffer().then(data => MEDIA.put(key, data, {customMetadata: {digest}})))
    headers.set("X-Media-Cache", "miss")
  }
  return new Response(res.body, {headers})
}
