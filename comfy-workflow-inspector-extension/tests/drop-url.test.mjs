import assert from "node:assert/strict";
import test from "node:test";

import {
  droppedImageUrl,
  fetchDroppedImage,
  filenameForImageUrl,
  hostPermissionPattern
} from "../drop-url.js";

function transfer(values) {
  return { getData: (type) => values[type] || "" };
}

class TestFile extends Blob {
  constructor(parts, name, options) {
    super(parts, options);
    this.name = name;
  }
}

test("extracts the first usable URL from a URI list", () => {
  const result = droppedImageUrl(transfer({
    "text/uri-list": "# dragged image\nhttps://images.example.com/output.png\n"
  }));
  assert.equal(result, "https://images.example.com/output.png");
});

test("falls back to Chrome's DownloadURL drag payload", () => {
  const result = droppedImageUrl(transfer({
    DownloadURL: "image/webp:output.webp:https://cdn.example.com/a/output.webp"
  }));
  assert.equal(result, "https://cdn.example.com/a/output.webp");
});

test("builds a narrow host permission without retaining the path or port", () => {
  assert.equal(
    hostPermissionPattern("https://images.example.com:8443/private/output.png"),
    "https://images.example.com/*"
  );
});

test("derives safe filenames from URLs and response metadata", () => {
  assert.equal(filenameForImageUrl("https://example.com/renders/final%20image.png"), "final image.png");
  assert.equal(filenameForImageUrl("https://example.com/render?id=1", "image/webp"), "render.webp");
  assert.equal(
    filenameForImageUrl("https://example.com/render", "image/png", "attachment; filename=ComfyUI.png"),
    "ComfyUI.png"
  );
});

test("requests access only to the dropped image host and returns a file", async () => {
  const requests = [];
  const permissionsApi = {
    request: async (request) => {
      requests.push(request);
      return true;
    }
  };
  const bytes = new Uint8Array([0x89, 0x50, 0x4e, 0x47]);
  const fetchImpl = async () => new Response(bytes, {
    status: 200,
    headers: { "content-type": "image/png" }
  });
  const file = await fetchDroppedImage("https://images.example.com/output", {
    permissionsApi,
    fetchImpl,
    FileClass: TestFile
  });

  assert.deepEqual(requests, [{ origins: ["https://images.example.com/*"] }]);
  assert.equal(file.name, "output.png");
  assert.equal(file.type, "image/png");
  assert.equal(file.size, 4);
});

test("stops when access to the image host is denied", async () => {
  await assert.rejects(
    fetchDroppedImage("https://private.example.com/output.png", {
      permissionsApi: { request: async () => false },
      fetchImpl: async () => { throw new Error("fetch should not run"); },
      FileClass: TestFile
    }),
    /was not granted/
  );
});

test("explains why page-private blob images cannot be fetched", async () => {
  await assert.rejects(
    fetchDroppedImage("blob:https://example.com/6ef9", {
      permissionsApi: { request: async () => true },
      FileClass: TestFile
    }),
    /page-private blob URL/
  );
});
