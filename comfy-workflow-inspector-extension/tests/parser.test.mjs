import assert from "node:assert/strict";
import test from "node:test";

import {
  detectFormat,
  extractTextPrompts,
  inspectFile,
  isApiPrompt,
  isUiWorkflow,
  replaceNonFiniteJsonNumbers
} from "../parser.js";

const encoder = new TextEncoder();

const workflow = {
  last_node_id: 2,
  last_link_id: 1,
  nodes: [
    { id: 1, type: "KSampler" },
    { id: 2, type: "SaveImage" }
  ],
  links: [[1, 1, 0, 2, 0, "IMAGE"]],
  version: 0.4
};

const apiPrompt = {
  "1": { class_type: "KSampler", inputs: { cfg: 7 } },
  "2": { class_type: "SaveImage", inputs: { images: ["1", 0] } }
};

const workflowWithText = {
  last_node_id: 3,
  last_link_id: 2,
  nodes: [
    { id: 1, type: "CLIPTextEncode", widgets_values: ["a glass city at sunrise"] },
    { id: 2, type: "CLIPTextEncode", widgets_values: ["blurry, low contrast"] },
    {
      id: 3,
      type: "KSampler",
      inputs: [
        { name: "positive", link: 1 },
        { name: "negative", link: 2 }
      ]
    }
  ],
  links: [
    [1, 1, 0, 3, 1, "CONDITIONING"],
    [2, 2, 0, 3, 2, "CONDITIONING"]
  ],
  version: 0.4
};

const apiPromptWithText = {
  "1": { class_type: "CLIPTextEncode", inputs: { text: "a glass city at sunrise" } },
  "2": { class_type: "CLIPTextEncode", inputs: { text: "blurry, low contrast" } },
  "3": { class_type: "ConditioningCombine", inputs: { conditioning_1: ["1", 0] } },
  "4": {
    class_type: "KSampler",
    inputs: { positive: ["3", 0], negative: ["2", 0] }
  }
};

function concat(...parts) {
  const length = parts.reduce((total, part) => total + part.length, 0);
  const output = new Uint8Array(length);
  let offset = 0;
  for (const part of parts) {
    output.set(part, offset);
    offset += part.length;
  }
  return output;
}

function uint32BE(value) {
  const bytes = new Uint8Array(4);
  new DataView(bytes.buffer).setUint32(0, value, false);
  return bytes;
}

function pngChunk(type, data) {
  return concat(uint32BE(data.length), encoder.encode(type), data, new Uint8Array(4));
}

function pngText(key, value) {
  return pngChunk("tEXt", concat(encoder.encode(key), new Uint8Array([0]), encoder.encode(value)));
}

function makePng() {
  const signature = new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);
  return concat(
    signature,
    pngText("workflow", JSON.stringify(workflow)),
    pngText("prompt", JSON.stringify(apiPrompt)),
    pngChunk("IEND", new Uint8Array())
  );
}

function makeTiffWithAscii(text) {
  const value = concat(encoder.encode(text), new Uint8Array([0]));
  const bytes = new Uint8Array(26 + value.length);
  const view = new DataView(bytes.buffer);
  bytes.set(encoder.encode("II"), 0);
  view.setUint16(2, 42, true);
  view.setUint32(4, 8, true);
  view.setUint16(8, 1, true);
  view.setUint16(10, 0x010e, true);
  view.setUint16(12, 2, true);
  view.setUint32(14, value.length, true);
  view.setUint32(18, 26, true);
  view.setUint32(22, 0, true);
  bytes.set(value, 26);
  return bytes;
}

function makeWebp() {
  const exif = concat(encoder.encode("Exif"), new Uint8Array([0, 0]), makeTiffWithAscii(`workflow:${JSON.stringify(workflow)}`));
  const paddedLength = exif.length + (exif.length % 2);
  const bytes = new Uint8Array(12 + 8 + paddedLength);
  const view = new DataView(bytes.buffer);
  bytes.set(encoder.encode("RIFF"), 0);
  view.setUint32(4, bytes.length - 8, true);
  bytes.set(encoder.encode("WEBP"), 8);
  bytes.set(encoder.encode("EXIF"), 12);
  view.setUint32(16, exif.length, true);
  bytes.set(exif, 20);
  return bytes;
}

function uint32LE(value) {
  const bytes = new Uint8Array(4);
  new DataView(bytes.buffer).setUint32(0, value, true);
  return bytes;
}

function makeFlac() {
  const vendor = encoder.encode("ComfyUI test");
  const comments = [
    encoder.encode(`workflow=${JSON.stringify(workflow)}`),
    encoder.encode(`prompt=${JSON.stringify(apiPrompt)}`)
  ];
  const commentBlock = concat(
    uint32LE(vendor.length),
    vendor,
    uint32LE(comments.length),
    ...comments.flatMap((comment) => [uint32LE(comment.length), comment])
  );
  const blockHeader = new Uint8Array([
    0x84,
    (commentBlock.length >>> 16) & 0xff,
    (commentBlock.length >>> 8) & 0xff,
    commentBlock.length & 0xff
  ]);
  return concat(encoder.encode("fLaC"), blockHeader, commentBlock);
}

function makeLatent() {
  const header = encoder.encode(JSON.stringify({
    __metadata__: {
      workflow: JSON.stringify(workflow),
      prompt: JSON.stringify(apiPrompt)
    },
    latent_tensor: { dtype: "F32", shape: [1], data_offsets: [0, 4] }
  }));
  return concat(uint32LE(header.length), new Uint8Array(4), header, new Uint8Array(4));
}

function fileLike(name, type, bytes) {
  return {
    name,
    type,
    size: bytes.length,
    arrayBuffer: async () => bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength)
  };
}

test("recognizes the supported container signatures", () => {
  assert.equal(detectFormat(makePng(), "wrong.bin"), "png");
  assert.equal(detectFormat(makeWebp(), "wrong.bin"), "webp");
  assert.equal(detectFormat(makeFlac(), "wrong.bin"), "flac");
  assert.equal(detectFormat(encoder.encode("{}"), "workflow.json"), "json");
  assert.equal(detectFormat(makeLatent(), "sample.latent"), "latent");
});

test("extracts workflow and API prompt from PNG text chunks", async () => {
  const result = await inspectFile(fileLike("output.png", "image/png", makePng()));
  assert.equal(result.status, "workflow");
  assert.equal(result.workflow.valid, true);
  assert.equal(result.prompt.valid, true);
  assert.equal(result.summary.nodeCount, 2);
  assert.equal(result.summary.linkCount, 1);
  assert.deepEqual(result.workflow.parsed, workflow);
});

test("extracts workflow from a prefixed WebP EXIF chunk", async () => {
  const result = await inspectFile(fileLike("output.webp", "image/webp", makeWebp()));
  assert.equal(result.status, "workflow");
  assert.equal(result.workflow.sourceKey, "workflow");
  assert.deepEqual(result.workflow.parsed, workflow);
});

test("extracts workflow and prompt from FLAC Vorbis comments", async () => {
  const result = await inspectFile(fileLike("output.flac", "audio/flac", makeFlac()));
  assert.equal(result.workflow.valid, true);
  assert.equal(result.prompt.valid, true);
  assert.equal(result.metadataKeys.length, 2);
});

test("classifies saved UI workflow JSON", async () => {
  const bytes = encoder.encode(JSON.stringify(workflow));
  const result = await inspectFile(fileLike("workflow.json", "application/json", bytes));
  assert.equal(result.workflow.valid, true);
  assert.equal(result.prompt.present, false);
  assert.equal(isUiWorkflow(result.workflow.parsed), true);
});

test("classifies API-format JSON and tolerates Python non-finite values", async () => {
  const bytes = encoder.encode('{"1":{"class_type":"KSampler","inputs":{"cfg":NaN,"denoise":Infinity}}}');
  const result = await inspectFile(fileLike("api.json", "application/json", bytes));
  assert.equal(result.status, "prompt");
  assert.equal(isApiPrompt(result.prompt.parsed), true);
  assert.equal(result.prompt.parsed["1"].inputs.cfg, null);
  assert.equal(result.prompt.parsed["1"].inputs.denoise, null);
});

test("extracts positive and negative text prompts from API graph connections", () => {
  const prompts = extractTextPrompts(null, apiPromptWithText);
  assert.deepEqual(prompts.positive, ["a glass city at sunrise"]);
  assert.deepEqual(prompts.negative, ["blurry, low contrast"]);
  assert.deepEqual(prompts.other, []);
});

test("extracts text prompts from UI workflow widgets when no API prompt exists", () => {
  const prompts = extractTextPrompts(workflowWithText, null);
  assert.deepEqual(prompts.positive, ["a glass city at sunrise"]);
  assert.deepEqual(prompts.negative, ["blurry, low contrast"]);
  assert.deepEqual(prompts.other, []);
});

test("extracts ComfyUI metadata from a latent safetensors header", async () => {
  const result = await inspectFile(fileLike("sample.latent", "", makeLatent()));
  assert.equal(result.format, "latent");
  assert.equal(result.workflow.valid, true);
  assert.equal(result.prompt.valid, true);
});

test("does not replace non-finite names inside JSON strings", () => {
  const transformed = replaceNonFiniteJsonNumbers('{"label":"NaN Infinity -Infinity","value":NaN}');
  assert.equal(transformed, '{"label":"NaN Infinity -Infinity","value":null}');
});

test("rejects truncated PNG chunks without reading out of bounds", async () => {
  const broken = concat(
    new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]),
    uint32BE(200),
    encoder.encode("tEXt"),
    encoder.encode("workflow")
  );
  const result = await inspectFile(fileLike("broken.png", "image/png", broken));
  assert.equal(result.status, "none");
  assert.equal(result.warnings.length, 1);
});
