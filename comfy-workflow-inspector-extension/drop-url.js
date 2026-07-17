const MAX_REMOTE_BYTES = 512 * 1024 * 1024;
const REMOTE_SCHEMES = new Set(["http:", "https:"]);
const DROPPABLE_SCHEMES = new Set([...REMOTE_SCHEMES, "data:", "blob:"]);

function validDroppedUrl(candidate) {
  if (!candidate) return null;
  try {
    const url = new URL(candidate.trim());
    return DROPPABLE_SCHEMES.has(url.protocol) ? url.href : null;
  } catch {
    return null;
  }
}

function firstUriListUrl(value) {
  for (const line of String(value || "").split(/\r?\n/)) {
    const candidate = line.trim();
    if (!candidate || candidate.startsWith("#")) continue;
    const url = validDroppedUrl(candidate);
    if (url) return url;
  }
  return null;
}

function imageUrlFromHtml(value) {
  if (!value || typeof DOMParser === "undefined") return null;
  const document = new DOMParser().parseFromString(value, "text/html");
  return validDroppedUrl(document.querySelector("img[src]")?.getAttribute("src"));
}

export function droppedImageUrl(dataTransfer) {
  if (!dataTransfer || typeof dataTransfer.getData !== "function") return null;
  const htmlUrl = imageUrlFromHtml(dataTransfer.getData("text/html"));
  if (htmlUrl) return htmlUrl;

  const uriUrl = firstUriListUrl(dataTransfer.getData("text/uri-list"));
  if (uriUrl) return uriUrl;

  const downloadUrl = String(dataTransfer.getData("DownloadURL") || "");
  const downloadMatch = downloadUrl.match(/^[^:]+:[^:]*:(.+)$/s);
  const parsedDownloadUrl = validDroppedUrl(downloadMatch?.[1]);
  if (parsedDownloadUrl) return parsedDownloadUrl;

  return validDroppedUrl(dataTransfer.getData("text/plain"));
}

export function hostPermissionPattern(value) {
  const url = new URL(value);
  if (!REMOTE_SCHEMES.has(url.protocol)) return null;
  return `${url.protocol}//${url.hostname}/*`;
}

function contentDispositionFilename(value) {
  if (!value) return null;
  const utf8Match = value.match(/filename\*=UTF-8''([^;]+)/i);
  if (utf8Match) {
    try { return decodeURIComponent(utf8Match[1].trim()); }
    catch { return utf8Match[1].trim(); }
  }
  return value.match(/filename="([^"]+)"/i)?.[1] || value.match(/filename=([^;]+)/i)?.[1]?.trim() || null;
}

function safeFilename(value) {
  return String(value || "").replace(/[\\/:*?"<>|\x00-\x1f]/g, "-").trim();
}

export function filenameForImageUrl(value, contentType = "", contentDisposition = "") {
  const fromHeader = safeFilename(contentDispositionFilename(contentDisposition));
  if (fromHeader) return fromHeader;

  let fromPath = "";
  try {
    const url = new URL(value);
    if (REMOTE_SCHEMES.has(url.protocol)) fromPath = safeFilename(decodeURIComponent(url.pathname.split("/").pop() || ""));
  } catch {
    // A fallback filename is added below.
  }
  if (fromPath && /\.[a-z0-9]{2,8}$/i.test(fromPath)) return fromPath;

  const extension = contentType.toLowerCase().includes("webp") ? ".webp"
    : contentType.toLowerCase().includes("png") ? ".png"
      : "";
  return `${fromPath || "dropped-image"}${extension}`;
}

export async function fetchDroppedImage(
  value,
  {
    permissionsApi = globalThis.chrome?.permissions,
    fetchImpl = globalThis.fetch,
    FileClass = globalThis.File
  } = {}
) {
  const url = new URL(value);
  if (url.protocol === "blob:") {
    throw new Error("This image uses a page-private blob URL. Download it first, then drop the saved file here.");
  }
  if (!REMOTE_SCHEMES.has(url.protocol) && url.protocol !== "data:") {
    throw new Error("Only HTTP, HTTPS, and data-image URLs can be inspected.");
  }

  const permissionPattern = hostPermissionPattern(url.href);
  if (permissionPattern) {
    if (!permissionsApi?.request) throw new Error("Chrome host permissions are unavailable in this panel.");
    const granted = await permissionsApi.request({ origins: [permissionPattern] });
    if (!granted) throw new Error(`Access to ${url.hostname} was not granted.`);
  }

  const response = await fetchImpl(url.href, { credentials: "include" });
  if (!response.ok) throw new Error(`The image server returned HTTP ${response.status}.`);
  const declaredLength = Number(response.headers.get("content-length"));
  if (Number.isFinite(declaredLength) && declaredLength > MAX_REMOTE_BYTES) {
    throw new Error("This image is larger than the 512 MB safety limit.");
  }
  const blob = await response.blob();
  if (blob.size > MAX_REMOTE_BYTES) throw new Error("This image is larger than the 512 MB safety limit.");
  const name = filenameForImageUrl(
    url.href,
    blob.type || response.headers.get("content-type") || "",
    response.headers.get("content-disposition") || ""
  );
  if (typeof FileClass === "function") {
    return new FileClass([blob], name, { type: blob.type || "application/octet-stream" });
  }
  return {
    name,
    type: blob.type || "application/octet-stream",
    size: blob.size,
    arrayBuffer: () => blob.arrayBuffer()
  };
}
