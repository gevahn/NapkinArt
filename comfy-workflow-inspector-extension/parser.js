const UTF8 = new TextDecoder("utf-8");
const LATIN1 = new TextDecoder("latin1");
const MAX_FILE_BYTES = 512 * 1024 * 1024;
const MAX_METADATA_BYTES = 64 * 1024 * 1024;
const MAX_CONTAINER_ITEMS = 100_000;

export const SUPPORTED_FILE_ACCEPT = [
  ".png",
  ".webp",
  ".flac",
  ".json",
  ".latent",
  ".safetensors"
].join(",");

export const FORMAT_LABELS = Object.freeze({
  png: "PNG",
  webp: "WebP",
  flac: "FLAC",
  json: "JSON",
  latent: "ComfyUI latent",
  unknown: "Unsupported"
});

function extensionOf(name = "") {
  const index = name.lastIndexOf(".");
  return index < 0 ? "" : name.slice(index).toLowerCase();
}

function hasBytes(bytes, offset, expected) {
  if (offset < 0 || offset + expected.length > bytes.length) return false;
  return expected.every((value, index) => bytes[offset + index] === value);
}

function fourCC(bytes, offset) {
  if (offset < 0 || offset + 4 > bytes.length) return "";
  return String.fromCharCode(...bytes.subarray(offset, offset + 4));
}

export function detectFormat(bytes, filename = "", mimeType = "") {
  if (hasBytes(bytes, 0, [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a])) {
    return "png";
  }
  if (fourCC(bytes, 0) === "RIFF" && fourCC(bytes, 8) === "WEBP") {
    return "webp";
  }
  if (fourCC(bytes, 0) === "fLaC") return "flac";

  const extension = extensionOf(filename);
  if (extension === ".latent" || extension === ".safetensors") return "latent";
  if (extension === ".json" || mimeType === "application/json") return "json";

  const firstText = UTF8.decode(bytes.subarray(0, Math.min(bytes.length, 256)))
    .replace(/^\uFEFF/, "")
    .trimStart();
  if (firstText.startsWith("{") || firstText.startsWith("[")) return "json";
  return "unknown";
}

function findNull(bytes, start, end) {
  for (let index = start; index < end; index += 1) {
    if (bytes[index] === 0) return index;
  }
  return -1;
}

function decodeTrimmed(bytes, decoder = UTF8) {
  return decoder.decode(bytes).replace(/\0+$/g, "");
}

function assignMetadata(metadata, key, value) {
  const cleanKey = String(key ?? "").trim();
  if (!cleanKey || value === undefined || value === null) return;
  metadata[cleanKey] = typeof value === "string" ? value.replace(/\0+$/g, "") : value;
}

async function inflateZlib(bytes) {
  if (bytes.length > MAX_METADATA_BYTES) {
    throw new Error("Compressed metadata is too large to inspect safely.");
  }
  if (typeof DecompressionStream === "undefined") {
    throw new Error("This browser does not support compressed PNG metadata.");
  }
  const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("deflate"));
  const buffer = await new Response(stream).arrayBuffer();
  if (buffer.byteLength > MAX_METADATA_BYTES) {
    throw new Error("Decompressed metadata is too large to inspect safely.");
  }
  return new Uint8Array(buffer);
}

export async function parsePng(bytes) {
  const metadata = {};
  const warnings = [];
  if (!hasBytes(bytes, 0, [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a])) {
    throw new Error("The file does not have a valid PNG signature.");
  }

  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let offset = 8;
  let itemCount = 0;

  while (offset + 12 <= bytes.length && itemCount < MAX_CONTAINER_ITEMS) {
    itemCount += 1;
    const length = view.getUint32(offset, false);
    const type = fourCC(bytes, offset + 4);
    const dataStart = offset + 8;
    const dataEnd = dataStart + length;
    const nextOffset = dataEnd + 4;
    if (length > bytes.length || dataEnd > bytes.length || nextOffset > bytes.length) {
      warnings.push(`Stopped at a truncated ${type || "PNG"} chunk.`);
      break;
    }

    try {
      if (type === "tEXt" || type === "comf") {
        const keywordEnd = findNull(bytes, dataStart, dataEnd);
        if (keywordEnd >= 0) {
          const keyword = decodeTrimmed(bytes.subarray(dataStart, keywordEnd), LATIN1);
          const text = decodeTrimmed(bytes.subarray(keywordEnd + 1, dataEnd), LATIN1);
          assignMetadata(metadata, keyword, text);
        }
      } else if (type === "zTXt") {
        const keywordEnd = findNull(bytes, dataStart, dataEnd);
        if (keywordEnd >= 0 && keywordEnd + 2 <= dataEnd) {
          const keyword = decodeTrimmed(bytes.subarray(dataStart, keywordEnd), LATIN1);
          const method = bytes[keywordEnd + 1];
          if (method !== 0) {
            warnings.push(`Skipped zTXt field “${keyword}” with an unknown compression method.`);
          } else {
            const inflated = await inflateZlib(bytes.subarray(keywordEnd + 2, dataEnd));
            assignMetadata(metadata, keyword, decodeTrimmed(inflated, LATIN1));
          }
        }
      } else if (type === "iTXt") {
        const keywordEnd = findNull(bytes, dataStart, dataEnd);
        if (keywordEnd >= 0 && keywordEnd + 3 <= dataEnd) {
          const keyword = decodeTrimmed(bytes.subarray(dataStart, keywordEnd), LATIN1);
          const compressed = bytes[keywordEnd + 1] === 1;
          const method = bytes[keywordEnd + 2];
          let cursor = keywordEnd + 3;
          const languageEnd = findNull(bytes, cursor, dataEnd);
          if (languageEnd < 0) throw new Error("Missing iTXt language terminator.");
          cursor = languageEnd + 1;
          const translatedEnd = findNull(bytes, cursor, dataEnd);
          if (translatedEnd < 0) throw new Error("Missing iTXt keyword terminator.");
          cursor = translatedEnd + 1;
          let content = bytes.subarray(cursor, dataEnd);
          if (compressed) {
            if (method !== 0) throw new Error("Unknown iTXt compression method.");
            content = await inflateZlib(content);
          }
          assignMetadata(metadata, keyword, decodeTrimmed(content, UTF8));
        }
      }
    } catch (error) {
      warnings.push(`Could not read PNG field in ${type}: ${error.message}`);
    }

    offset = nextOffset;
    if (type === "IEND") break;
  }

  if (itemCount >= MAX_CONTAINER_ITEMS) warnings.push("PNG chunk limit reached.");
  return { metadata, warnings };
}

function stripExifCharsetPrefix(bytes) {
  const prefixes = [
    ["ASCII", 8, "latin1"],
    ["UNICODE", 8, "utf-16"],
    ["JIS", 8, "utf-8"]
  ];
  for (const [label, length, encoding] of prefixes) {
    if (decodeTrimmed(bytes.subarray(0, label.length), LATIN1) === label) {
      try {
        return new TextDecoder(encoding).decode(bytes.subarray(length)).replace(/\0+$/g, "");
      } catch {
        return UTF8.decode(bytes.subarray(length)).replace(/\0+$/g, "");
      }
    }
  }
  return UTF8.decode(bytes).replace(/\0+$/g, "");
}

const EXIF_TAG_NAMES = Object.freeze({
  0x010e: "ImageDescription",
  0x010f: "Make",
  0x0110: "Model",
  0x0131: "Software",
  0x8298: "Copyright",
  0x9286: "UserComment",
  0x9c9c: "XPComment"
});

function extractKeyedText(text, metadata, fallbackKey) {
  const clean = String(text ?? "").replace(/\0+$/g, "").trim();
  if (!clean) return;

  const parsed = safeParseJson(clean);
  if (parsed.ok && parsed.value && typeof parsed.value === "object") {
    if (Object.hasOwn(parsed.value, "workflow")) assignMetadata(metadata, "workflow", parsed.value.workflow);
    if (Object.hasOwn(parsed.value, "prompt")) assignMetadata(metadata, "prompt", parsed.value.prompt);
    if (Object.hasOwn(parsed.value, "Workflow")) assignMetadata(metadata, "Workflow", parsed.value.Workflow);
    if (Object.hasOwn(parsed.value, "Prompt")) assignMetadata(metadata, "Prompt", parsed.value.Prompt);
    if (
      Object.hasOwn(parsed.value, "workflow") ||
      Object.hasOwn(parsed.value, "prompt") ||
      Object.hasOwn(parsed.value, "Workflow") ||
      Object.hasOwn(parsed.value, "Prompt")
    ) return;
  }

  const colon = clean.indexOf(":");
  const possibleKey = colon > 0 ? clean.slice(0, colon).trim() : "";
  if (/^[A-Za-z][A-Za-z0-9 _-]{0,63}$/.test(possibleKey)) {
    assignMetadata(metadata, possibleKey, clean.slice(colon + 1));
  } else {
    assignMetadata(metadata, fallbackKey, clean);
  }
}

function parseTiffExif(bytes, metadata, warnings) {
  if (bytes.length < 8) {
    warnings.push("The WebP EXIF chunk is too short.");
    return;
  }
  const byteOrder = fourCC(bytes, 0).slice(0, 2);
  const littleEndian = byteOrder === "II";
  if (!littleEndian && byteOrder !== "MM") {
    warnings.push("The WebP EXIF chunk has no TIFF byte-order marker.");
    return;
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const read16 = (offset) => offset + 2 <= bytes.length ? view.getUint16(offset, littleEndian) : null;
  const read32 = (offset) => offset + 4 <= bytes.length ? view.getUint32(offset, littleEndian) : null;
  if (read16(2) !== 42) {
    warnings.push("The WebP EXIF TIFF header is invalid.");
    return;
  }

  const typeSizes = { 1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 7: 1, 9: 4, 10: 8 };
  const pending = [read32(4)];
  const visited = new Set();
  let entryCount = 0;

  while (pending.length && entryCount < MAX_CONTAINER_ITEMS) {
    const ifdOffset = pending.shift();
    if (!Number.isInteger(ifdOffset) || ifdOffset < 0 || ifdOffset + 2 > bytes.length || visited.has(ifdOffset)) continue;
    visited.add(ifdOffset);
    const count = read16(ifdOffset);
    if (!Number.isInteger(count)) continue;

    for (let index = 0; index < count && entryCount < MAX_CONTAINER_ITEMS; index += 1) {
      entryCount += 1;
      const entryOffset = ifdOffset + 2 + index * 12;
      if (entryOffset + 12 > bytes.length) break;
      const tag = read16(entryOffset);
      const type = read16(entryOffset + 2);
      const valueCount = read32(entryOffset + 4);
      const byteLength = (typeSizes[type] ?? 0) * valueCount;
      if (!byteLength || byteLength > MAX_METADATA_BYTES) continue;
      const valueOffset = byteLength <= 4 ? entryOffset + 8 : read32(entryOffset + 8);
      if (!Number.isInteger(valueOffset) || valueOffset < 0 || valueOffset + byteLength > bytes.length) continue;
      const valueBytes = bytes.subarray(valueOffset, valueOffset + byteLength);

      if ((tag === 0x8769 || tag === 0x8825 || tag === 0xa005) && valueCount === 1) {
        const pointer = byteLength <= 4 ? read32(entryOffset + 8) : read32(valueOffset);
        if (pointer !== null) pending.push(pointer);
      }

      let text = "";
      if (type === 2) text = decodeTrimmed(valueBytes, UTF8);
      else if (tag === 0x9286 || type === 7) text = stripExifCharsetPrefix(valueBytes);
      else if (tag === 0x9c9c) {
        try { text = new TextDecoder(littleEndian ? "utf-16le" : "utf-16be").decode(valueBytes).replace(/\0+$/g, ""); }
        catch { text = UTF8.decode(valueBytes).replace(/\0+$/g, ""); }
      }
      if (text) extractKeyedText(text, metadata, EXIF_TAG_NAMES[tag] || `EXIF 0x${tag.toString(16)}`);
    }

    const nextOffsetLocation = ifdOffset + 2 + count * 12;
    const nextIfd = read32(nextOffsetLocation);
    if (nextIfd) pending.push(nextIfd);
  }
  if (entryCount >= MAX_CONTAINER_ITEMS) warnings.push("EXIF entry limit reached.");
}

export function parseWebp(bytes) {
  const metadata = {};
  const warnings = [];
  if (fourCC(bytes, 0) !== "RIFF" || fourCC(bytes, 8) !== "WEBP") {
    throw new Error("The file does not have a valid WebP signature.");
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let offset = 12;
  let itemCount = 0;
  while (offset + 8 <= bytes.length && itemCount < MAX_CONTAINER_ITEMS) {
    itemCount += 1;
    const type = fourCC(bytes, offset);
    const length = view.getUint32(offset + 4, true);
    const dataStart = offset + 8;
    const dataEnd = dataStart + length;
    if (length > bytes.length || dataEnd > bytes.length) {
      warnings.push(`Stopped at a truncated ${type || "WebP"} chunk.`);
      break;
    }
    if (type === "EXIF") {
      let exif = bytes.subarray(dataStart, dataEnd);
      if (hasBytes(exif, 0, [0x45, 0x78, 0x69, 0x66, 0x00, 0x00])) exif = exif.subarray(6);
      parseTiffExif(exif, metadata, warnings);
    } else if (type === "XMP ") {
      const xmp = decodeTrimmed(bytes.subarray(dataStart, dataEnd), UTF8);
      if (xmp) assignMetadata(metadata, "XMP", xmp);
    }
    offset = dataEnd + (length % 2);
  }
  if (itemCount >= MAX_CONTAINER_ITEMS) warnings.push("WebP chunk limit reached.");
  return { metadata, warnings };
}

function readUint24BE(view, offset) {
  return (view.getUint8(offset) << 16) | (view.getUint8(offset + 1) << 8) | view.getUint8(offset + 2);
}

function parseVorbisComments(bytes, metadata, warnings) {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let offset = 0;
  if (offset + 4 > bytes.length) return;
  const vendorLength = view.getUint32(offset, true);
  offset += 4;
  if (vendorLength > bytes.length || offset + vendorLength + 4 > bytes.length) {
    warnings.push("The FLAC Vorbis comment header is truncated.");
    return;
  }
  offset += vendorLength;
  const count = view.getUint32(offset, true);
  offset += 4;
  for (let index = 0; index < count && index < MAX_CONTAINER_ITEMS; index += 1) {
    if (offset + 4 > bytes.length) break;
    const length = view.getUint32(offset, true);
    offset += 4;
    if (length > MAX_METADATA_BYTES || offset + length > bytes.length) {
      warnings.push("Stopped at a truncated FLAC comment.");
      break;
    }
    const comment = decodeTrimmed(bytes.subarray(offset, offset + length), UTF8);
    offset += length;
    const equals = comment.indexOf("=");
    if (equals > 0) assignMetadata(metadata, comment.slice(0, equals), comment.slice(equals + 1));
  }
  if (count > MAX_CONTAINER_ITEMS) warnings.push("FLAC comment limit reached.");
}

export function parseFlac(bytes) {
  const metadata = {};
  const warnings = [];
  if (fourCC(bytes, 0) !== "fLaC") throw new Error("The file does not have a valid FLAC signature.");
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let offset = 4;
  let itemCount = 0;
  while (offset + 4 <= bytes.length && itemCount < MAX_CONTAINER_ITEMS) {
    itemCount += 1;
    const header = view.getUint8(offset);
    const isLast = (header & 0x80) !== 0;
    const blockType = header & 0x7f;
    const blockLength = readUint24BE(view, offset + 1);
    const dataStart = offset + 4;
    const dataEnd = dataStart + blockLength;
    if (blockLength > bytes.length || dataEnd > bytes.length) {
      warnings.push("Stopped at a truncated FLAC metadata block.");
      break;
    }
    if (blockType === 4) parseVorbisComments(bytes.subarray(dataStart, dataEnd), metadata, warnings);
    offset = dataEnd;
    if (isLast) break;
  }
  return { metadata, warnings };
}

function isBareTokenBoundary(character) {
  return !character || !/[A-Za-z0-9_$]/.test(character);
}

export function replaceNonFiniteJsonNumbers(text) {
  let output = "";
  let inString = false;
  let escaped = false;
  for (let index = 0; index < text.length; index += 1) {
    const character = text[index];
    if (inString) {
      output += character;
      if (escaped) escaped = false;
      else if (character === "\\") escaped = true;
      else if (character === '"') inString = false;
      continue;
    }
    if (character === '"') {
      inString = true;
      output += character;
      continue;
    }
    const candidates = ["-Infinity", "Infinity", "NaN"];
    const token = candidates.find((candidate) =>
      text.startsWith(candidate, index) &&
      isBareTokenBoundary(text[index - 1]) &&
      isBareTokenBoundary(text[index + candidate.length])
    );
    if (token) {
      output += "null";
      index += token.length - 1;
    } else {
      output += character;
    }
  }
  return output;
}

export function safeParseJson(text) {
  try {
    return { ok: true, value: JSON.parse(String(text).replace(/^\uFEFF/, "")) };
  } catch (firstError) {
    try {
      return { ok: true, value: JSON.parse(replaceNonFiniteJsonNumbers(String(text).replace(/^\uFEFF/, ""))) };
    } catch {
      return { ok: false, error: firstError.message };
    }
  }
}

export function isUiWorkflow(value) {
  return Boolean(value && typeof value === "object" && !Array.isArray(value) && Array.isArray(value.nodes));
}

export function isApiPrompt(value) {
  if (!value || typeof value !== "object" || Array.isArray(value)) return false;
  const nodes = Object.values(value);
  return nodes.length > 0 && nodes.every((node) => node && typeof node === "object" && typeof node.class_type === "string");
}

export function parseJsonDocument(bytes) {
  const text = UTF8.decode(bytes);
  const result = safeParseJson(text);
  if (!result.ok) throw new Error(`The JSON could not be parsed: ${result.error}`);
  const value = result.value;
  const metadata = {};
  if (isApiPrompt(value)) assignMetadata(metadata, "prompt", value);
  else if (isUiWorkflow(value)) assignMetadata(metadata, "workflow", value);
  else if (value && typeof value === "object" && !Array.isArray(value)) {
    for (const [key, fieldValue] of Object.entries(value)) assignMetadata(metadata, key, fieldValue);
  } else {
    assignMetadata(metadata, "document", value);
  }
  return { metadata, warnings: [] };
}

export function parseLatent(bytes) {
  const metadata = {};
  const warnings = [];
  if (bytes.length < 8) throw new Error("The latent file is too short to contain a safetensors header.");
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const low = view.getUint32(0, true);
  const high = view.getUint32(4, true);
  if (high !== 0 || low <= 1 || low > MAX_METADATA_BYTES || 8 + low > bytes.length) {
    throw new Error("The latent file has an invalid or unsupported safetensors header.");
  }
  const parsed = safeParseJson(UTF8.decode(bytes.subarray(8, 8 + low)));
  if (!parsed.ok || !parsed.value || typeof parsed.value !== "object") {
    throw new Error("The latent safetensors header is not valid JSON.");
  }
  const embedded = parsed.value.__metadata__;
  if (embedded && typeof embedded === "object") {
    for (const [key, value] of Object.entries(embedded)) assignMetadata(metadata, key, value);
  }
  return { metadata, warnings };
}

function findField(metadata, wanted) {
  const entry = Object.entries(metadata).find(([key]) => wanted.includes(key.toLowerCase()));
  return entry || null;
}

function parsePayload(entry, validator) {
  if (!entry) return { present: false, sourceKey: null, parsed: null, valid: false, rawText: "", parseError: null };
  const [sourceKey, raw] = entry;
  let parsed = raw;
  let parseError = null;
  if (typeof raw === "string") {
    const result = safeParseJson(raw);
    if (result.ok) parsed = result.value;
    else {
      parsed = null;
      parseError = result.error;
    }
  }
  const valid = parsed !== null && validator(parsed);
  return {
    present: true,
    sourceKey,
    parsed,
    valid,
    rawText: parsed !== null ? serializeForDisplay(parsed) : String(raw),
    parseError
  };
}

function promptPolarity(polarities, fallbackText = "") {
  if (polarities?.size === 1) return [...polarities][0];
  if (/negative/i.test(fallbackText)) return "negative";
  if (/positive/i.test(fallbackText)) return "positive";
  return "other";
}

function addPolarity(polarityByNode, nodeId, polarity) {
  const key = String(nodeId);
  if (!polarityByNode.has(key)) polarityByNode.set(key, new Set());
  polarityByNode.get(key).add(polarity);
}

function apiLinkNodeId(value, nodesById) {
  if (!Array.isArray(value) || value.length < 2 || !Number.isInteger(value[1])) return null;
  const nodeId = String(value[0]);
  return nodesById.has(nodeId) ? nodeId : null;
}

function extractApiTextPrompts(apiPrompt) {
  if (!isApiPrompt(apiPrompt)) return [];
  const nodesById = new Map(Object.entries(apiPrompt));
  const polarityByNode = new Map();

  const markUpstream = (startNodeId, polarity) => {
    const stack = [String(startNodeId)];
    const visited = new Set();
    while (stack.length) {
      const nodeId = stack.pop();
      if (visited.has(nodeId)) continue;
      visited.add(nodeId);
      addPolarity(polarityByNode, nodeId, polarity);
      const inputs = nodesById.get(nodeId)?.inputs;
      if (!inputs || typeof inputs !== "object") continue;
      for (const value of Object.values(inputs)) {
        const upstreamId = apiLinkNodeId(value, nodesById);
        if (upstreamId) stack.push(upstreamId);
      }
    }
  };

  for (const node of nodesById.values()) {
    const inputs = node?.inputs;
    if (!inputs || typeof inputs !== "object") continue;
    for (const polarity of ["positive", "negative"]) {
      const sourceId = apiLinkNodeId(inputs[polarity], nodesById);
      if (sourceId) markUpstream(sourceId, polarity);
    }
  }

  const entries = [];
  for (const [nodeId, node] of nodesById) {
    const type = String(node?.class_type || "");
    if (!/(text.*encode|prompt)/i.test(type) || !node.inputs || typeof node.inputs !== "object") continue;
    for (const [inputName, value] of Object.entries(node.inputs)) {
      if (typeof value !== "string" || !/^(text(?:_.+)?|prompt|positive_prompt|negative_prompt)$/i.test(inputName)) continue;
      const text = value.trim();
      if (!text) continue;
      const namedPolarity = /^negative_/i.test(inputName) ? "negative" : /^positive_/i.test(inputName) ? "positive" : null;
      entries.push({
        text,
        polarity: namedPolarity || promptPolarity(polarityByNode.get(nodeId), `${type} ${inputName}`),
        nodeType: type,
        source: "api"
      });
    }
  }
  return entries;
}

function uiLinkParts(link) {
  if (Array.isArray(link) && link.length >= 4) {
    return { id: link[0], originId: link[1], targetId: link[3] };
  }
  if (link && typeof link === "object") {
    return {
      id: link.id,
      originId: link.origin_id ?? link.originId,
      targetId: link.target_id ?? link.targetId
    };
  }
  return null;
}

function stringsFromWidgetValue(value, output = []) {
  if (typeof value === "string") {
    const text = value.trim();
    if (text) output.push(text);
  } else if (Array.isArray(value)) {
    for (const item of value) stringsFromWidgetValue(item, output);
  } else if (value && typeof value === "object") {
    for (const [key, item] of Object.entries(value)) {
      if (/text|prompt/i.test(key)) stringsFromWidgetValue(item, output);
    }
  }
  return output;
}

function extractUiTextPrompts(uiWorkflow) {
  if (!isUiWorkflow(uiWorkflow)) return [];
  const nodesById = new Map(uiWorkflow.nodes.map((node) => [String(node.id), node]));
  const linksById = new Map();
  const incomingByNode = new Map();

  for (const rawLink of Array.isArray(uiWorkflow.links) ? uiWorkflow.links : []) {
    const link = uiLinkParts(rawLink);
    if (!link || link.originId === undefined || link.targetId === undefined) continue;
    linksById.set(String(link.id), String(link.originId));
    const targetId = String(link.targetId);
    if (!incomingByNode.has(targetId)) incomingByNode.set(targetId, []);
    incomingByNode.get(targetId).push(String(link.originId));
  }

  const polarityByNode = new Map();
  const markUpstream = (startNodeId, polarity) => {
    const stack = [String(startNodeId)];
    const visited = new Set();
    while (stack.length) {
      const nodeId = stack.pop();
      if (visited.has(nodeId)) continue;
      visited.add(nodeId);
      addPolarity(polarityByNode, nodeId, polarity);
      for (const upstreamId of incomingByNode.get(nodeId) || []) stack.push(upstreamId);
    }
  };

  for (const node of uiWorkflow.nodes) {
    if (!Array.isArray(node.inputs)) continue;
    for (const input of node.inputs) {
      const name = String(input?.name || "").toLowerCase();
      if (name !== "positive" && name !== "negative") continue;
      const originId = linksById.get(String(input.link));
      if (originId) markUpstream(originId, name);
    }
  }

  const entries = [];
  for (const node of nodesById.values()) {
    const type = String(node?.type || "");
    if (!/(text.*encode|prompt)/i.test(type)) continue;
    const texts = stringsFromWidgetValue(node.widgets_values || []);
    for (const text of texts) {
      entries.push({
        text,
        polarity: promptPolarity(polarityByNode.get(String(node.id)), `${type} ${node.title || ""}`),
        nodeType: type,
        source: "workflow"
      });
    }
  }
  return entries;
}

export function extractTextPrompts(uiWorkflow, apiPrompt) {
  const apiEntries = extractApiTextPrompts(apiPrompt);
  const entries = apiEntries.length ? apiEntries : extractUiTextPrompts(uiWorkflow);
  const result = { positive: [], negative: [], other: [] };
  const seen = new Set();
  for (const entry of entries) {
    const key = `${entry.polarity}\0${entry.text}`;
    if (seen.has(key)) continue;
    seen.add(key);
    result[entry.polarity].push(entry.text);
  }
  return result;
}

function summarize(workflow, prompt) {
  const uiNodes = workflow.valid ? workflow.parsed.nodes : [];
  const apiNodes = prompt.valid ? Object.values(prompt.parsed) : [];
  const nodes = uiNodes.length ? uiNodes : apiNodes;
  const counts = new Map();
  for (const node of nodes) {
    const type = String(node?.type || node?.class_type || "Unknown");
    counts.set(type, (counts.get(type) || 0) + 1);
  }
  const nodeTypes = [...counts.entries()]
    .map(([type, count]) => ({ type, count }))
    .sort((left, right) => right.count - left.count || left.type.localeCompare(right.type));
  const textPrompts = extractTextPrompts(
    workflow.valid ? workflow.parsed : null,
    prompt.valid ? prompt.parsed : null
  );
  return {
    nodeCount: nodes.length,
    linkCount: workflow.valid && Array.isArray(workflow.parsed.links) ? workflow.parsed.links.length : null,
    nodeTypeCount: counts.size,
    nodeTypes,
    textPrompts
  };
}

export function serializeForDisplay(value) {
  if (typeof value === "string") {
    const parsed = safeParseJson(value);
    if (parsed.ok) return JSON.stringify(parsed.value, null, 2);
    return value;
  }
  try { return JSON.stringify(value, null, 2); }
  catch { return String(value); }
}

export async function inspectFile(file) {
  if (!file || typeof file.arrayBuffer !== "function") throw new Error("No readable file was provided.");
  if (Number.isFinite(file.size) && file.size > MAX_FILE_BYTES) {
    throw new Error("This file is larger than the 512 MB safety limit.");
  }
  const buffer = await file.arrayBuffer();
  const bytes = new Uint8Array(buffer);
  const format = detectFormat(bytes, file.name, file.type);
  let parsed;
  if (format === "png") parsed = await parsePng(bytes);
  else if (format === "webp") parsed = parseWebp(bytes);
  else if (format === "flac") parsed = parseFlac(bytes);
  else if (format === "json") parsed = parseJsonDocument(bytes);
  else if (format === "latent") parsed = parseLatent(bytes);
  else throw new Error("Unsupported file. Choose a PNG, WebP, FLAC, JSON, .latent, or .safetensors file.");

  const workflow = parsePayload(findField(parsed.metadata, ["workflow"]), isUiWorkflow);
  const prompt = parsePayload(findField(parsed.metadata, ["prompt"]), isApiPrompt);
  const summary = summarize(workflow, prompt);
  let status = "none";
  if (workflow.valid) status = "workflow";
  else if (workflow.present) status = "invalid-workflow";
  else if (prompt.valid) status = "prompt";

  return {
    filename: file.name || "Untitled file",
    size: Number(file.size) || bytes.length,
    mimeType: file.type || "",
    format,
    formatLabel: FORMAT_LABELS[format],
    metadata: parsed.metadata,
    metadataKeys: Object.keys(parsed.metadata),
    warnings: parsed.warnings,
    workflow,
    prompt,
    summary,
    status
  };
}
