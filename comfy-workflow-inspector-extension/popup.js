import { inspectFile, serializeForDisplay } from "./parser.js";
import { droppedImageUrl, fetchDroppedImage, filenameForImageUrl } from "./drop-url.js";

const dropZone = document.querySelector("#drop-zone");
const fileInput = document.querySelector("#file-input");
const resultsElement = document.querySelector("#results");
const emptyState = document.querySelector("#empty-state");
const activity = document.querySelector("#activity");
const activityCopy = document.querySelector("#activity-copy");
const clearButton = document.querySelector("#clear-button");
const toast = document.querySelector("#toast");
const previewUrls = new Set();
let toastTimer;

const STATUS_COPY = Object.freeze({
  workflow: ["Workflow found", "A valid ComfyUI graph is embedded in this file."],
  prompt: ["API prompt found", "This file contains an executable API prompt, but no UI graph workflow."],
  "invalid-workflow": ["Workflow metadata needs attention", "A workflow field exists, but it is not a valid ComfyUI UI graph."],
  none: ["No ComfyUI workflow found", "No workflow graph or valid API prompt was found in the readable metadata."],
  error: ["Could not inspect this file", "The file is unsupported, damaged, or exceeds a safety limit."]
});

function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function formatBytes(bytes) {
  if (!Number.isFinite(bytes) || bytes < 0) return "Unknown size";
  if (bytes < 1024) return `${bytes} B`;
  const units = ["KB", "MB", "GB"];
  let value = bytes / 1024;
  let unit = units[0];
  for (let index = 1; value >= 1024 && index < units.length; index += 1) {
    value /= 1024;
    unit = units[index];
  }
  return `${value >= 10 ? value.toFixed(1) : value.toFixed(2)} ${unit}`;
}

function showToast(message) {
  clearTimeout(toastTimer);
  toast.textContent = message;
  toast.classList.add("visible");
  toastTimer = setTimeout(() => toast.classList.remove("visible"), 1800);
}

async function copyText(text, label) {
  try {
    await navigator.clipboard.writeText(text);
  } catch {
    const textarea = document.createElement("textarea");
    textarea.value = text;
    textarea.style.position = "fixed";
    textarea.style.opacity = "0";
    document.body.append(textarea);
    textarea.select();
    document.execCommand("copy");
    textarea.remove();
  }
  showToast(`${label} copied`);
}

function safeJsonFilename(filename) {
  const stem = filename.replace(/\.[^.]+$/, "") || "workflow";
  return `${stem}-workflow.json`;
}

function downloadJson(filename, value) {
  const blob = new Blob([`${JSON.stringify(value, null, 2)}\n`], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = safeJsonFilename(filename);
  anchor.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
  showToast("Workflow exported");
}

function addMetric(container, label, value, positive = false) {
  const metric = element("div", "metric");
  metric.append(element("span", "metric-label", label));
  const valueElement = element("span", `metric-value${positive ? " yes" : ""}`, String(value));
  valueElement.title = String(value);
  metric.append(valueElement);
  container.append(metric);
}

function addDetails(container, label, content) {
  const details = document.createElement("details");
  details.append(element("summary", "", label));
  details.append(element("pre", "", content));
  container.append(details);
}

function renderMetadata(metadata) {
  const display = {};
  for (const [key, value] of Object.entries(metadata)) {
    const parsed = typeof value === "string" ? (() => {
      try { return JSON.parse(value); } catch { return value; }
    })() : value;
    display[key] = parsed;
  }
  return serializeForDisplay(display);
}

function makePreview(file) {
  if (!file.type?.startsWith("image/") && !/\.(png|webp)$/i.test(file.name)) return null;
  const url = URL.createObjectURL(file);
  previewUrls.add(url);
  const image = element("img", "file-preview");
  image.src = url;
  image.alt = "Preview of the inspected file";
  return image;
}

function addPromptGroup(container, label, prompts, variant) {
  if (!prompts.length) return;
  const group = element("section", `prompt-group ${variant}`);
  const heading = element("div", "prompt-heading");
  const title = element("span", "prompt-label", label);
  if (prompts.length > 1) title.append(element("span", "prompt-count", String(prompts.length)));
  heading.append(title);
  const copyButton = element("button", "prompt-copy", "Copy");
  copyButton.type = "button";
  copyButton.setAttribute("aria-label", `Copy ${label.toLowerCase()}`);
  copyButton.addEventListener("click", () => copyText(prompts.join("\n\n"), label));
  heading.append(copyButton);
  group.append(heading);
  const textContainer = element("div", "prompt-copytext");
  for (const prompt of prompts) textContainer.append(element("p", "prompt-text", prompt));
  group.append(textContainer);
  container.append(group);
}

function renderTextPrompts(textPrompts) {
  const container = element("div", "prompt-stack");
  addPromptGroup(container, "Positive prompt", textPrompts.positive, "positive");
  addPromptGroup(container, "Negative prompt", textPrompts.negative, "negative");
  addPromptGroup(container, "Text prompt", textPrompts.other, "other");
  return container;
}

function renderResult(file, result, error) {
  const status = error ? "error" : result.status;
  const [title, description] = STATUS_COPY[status];
  const card = element("article", "result-card");
  const heading = element("header", "result-heading");
  heading.append(element("span", `status-dot ${status}`));
  const identity = element("div", "file-identity");
  identity.append(element("h2", "file-name", file.name || "Untitled file"));
  identity.append(element("div", "file-meta", error
    ? `${formatBytes(file.size)} · Inspection failed`
    : `${result.formatLabel} · ${formatBytes(result.size)} · ${result.metadataKeys.length} metadata field${result.metadataKeys.length === 1 ? "" : "s"}`));
  heading.append(identity);
  card.append(heading);

  const body = element("div", "result-body");
  const banner = element("div", `status-banner ${status}`);
  banner.append(element("span", "status-glyph", status === "workflow" ? "✓" : status === "prompt" ? "↗" : status === "none" ? "–" : "!"));
  const bannerCopy = element("div", "");
  bannerCopy.append(element("p", "status-title", title));
  bannerCopy.append(element("p", "status-description", error ? error.message : description));
  banner.append(bannerCopy);
  body.append(banner);

  if (!error) {
    const contentRow = element("div", "content-row");
    const preview = makePreview(file);
    if (preview) contentRow.append(preview);
    else contentRow.classList.add("no-preview");

    const metrics = element("div", "metrics");
    addMetric(metrics, "UI workflow", result.workflow.valid ? "Yes" : result.workflow.present ? "Invalid" : "No", result.workflow.valid);
    addMetric(metrics, "API prompt", result.prompt.valid ? "Yes" : result.prompt.present ? "Invalid" : "No", result.prompt.valid);
    addMetric(metrics, "Nodes", result.summary.nodeCount);
    addMetric(metrics, "Links", result.summary.linkCount ?? "—");
    contentRow.append(metrics);
    body.append(contentRow);

    const promptStack = renderTextPrompts(result.summary.textPrompts);
    if (promptStack.childElementCount) body.append(promptStack);

    if (result.summary.nodeTypes.length) {
      const chips = element("div", "node-types");
      for (const { type, count } of result.summary.nodeTypes.slice(0, 10)) {
        const chip = element("span", "node-chip");
        chip.title = `${type}: ${count}`;
        chip.append(document.createTextNode(type));
        if (count > 1) chip.append(element("strong", "", ` ×${count}`));
        chips.append(chip);
      }
      if (result.summary.nodeTypes.length > 10) chips.append(element("span", "node-chip", `+${result.summary.nodeTypes.length - 10} types`));
      body.append(chips);
    }

    if (result.warnings.length) {
      const list = element("ul", "warning-list");
      for (const warning of result.warnings) list.append(element("li", "", warning));
      body.append(list);
    }

    const actions = element("div", "actions");
    if (result.workflow.parsed) {
      const exportButton = element("button", "action-button primary", "Export workflow");
      exportButton.type = "button";
      exportButton.addEventListener("click", () => downloadJson(file.name, result.workflow.parsed));
      actions.append(exportButton);
      const copyWorkflow = element("button", "action-button", "Copy workflow JSON");
      copyWorkflow.type = "button";
      copyWorkflow.addEventListener("click", () => copyText(result.workflow.rawText, "Workflow JSON"));
      actions.append(copyWorkflow);
    }
    if (result.prompt.parsed) {
      const copyPrompt = element("button", "action-button", "Copy API prompt");
      copyPrompt.type = "button";
      copyPrompt.addEventListener("click", () => copyText(result.prompt.rawText, "API prompt"));
      actions.append(copyPrompt);
    }
    if (actions.childElementCount) body.append(actions);

    const details = element("div", "details-stack");
    if (result.workflow.present) addDetails(details, `Workflow JSON · ${result.workflow.sourceKey}`, result.workflow.rawText);
    if (result.prompt.present) addDetails(details, `API prompt · ${result.prompt.sourceKey}`, result.prompt.rawText);
    if (result.metadataKeys.length) addDetails(details, `All metadata · ${result.metadataKeys.length} fields`, renderMetadata(result.metadata));
    if (details.childElementCount) body.append(details);
  }

  card.append(body);
  resultsElement.append(card);
}

async function inspectFiles(fileList) {
  const files = [...fileList];
  if (!files.length) return;
  emptyState.hidden = true;
  clearButton.hidden = false;
  activity.hidden = false;

  for (let index = 0; index < files.length; index += 1) {
    const file = files[index];
    activityCopy.textContent = `Inspecting ${index + 1} of ${files.length}: ${file.name}`;
    await new Promise((resolve) => requestAnimationFrame(resolve));
    try {
      const result = await inspectFile(file);
      renderResult(file, result, null);
    } catch (error) {
      renderResult(file, null, error instanceof Error ? error : new Error(String(error)));
    }
  }

  activity.hidden = true;
  fileInput.value = "";
}

async function inspectDroppedUrl(url) {
  emptyState.hidden = true;
  clearButton.hidden = false;
  activity.hidden = false;
  activityCopy.textContent = "Requesting access to the image…";
  try {
    const file = await fetchDroppedImage(url);
    await inspectFiles([file]);
  } catch (error) {
    const fallbackFile = {
      name: filenameForImageUrl(url),
      type: "",
      size: 0
    };
    renderResult(fallbackFile, null, error instanceof Error ? error : new Error(String(error)));
  } finally {
    activity.hidden = true;
  }
}

async function inspectDrop(dataTransfer) {
  if (dataTransfer.files?.length) {
    await inspectFiles(dataTransfer.files);
    return;
  }
  const url = droppedImageUrl(dataTransfer);
  if (url) {
    await inspectDroppedUrl(url);
    return;
  }
  showToast("That drop did not contain a readable image or file");
}

function clearResults() {
  resultsElement.replaceChildren();
  for (const url of previewUrls) URL.revokeObjectURL(url);
  previewUrls.clear();
  clearButton.hidden = true;
  emptyState.hidden = false;
}

fileInput.addEventListener("change", () => inspectFiles(fileInput.files));
clearButton.addEventListener("click", clearResults);

dropZone.addEventListener("keydown", (event) => {
  if (event.key === "Enter" || event.key === " ") {
    event.preventDefault();
    fileInput.click();
  }
});

for (const eventName of ["dragenter", "dragover"]) {
  dropZone.addEventListener(eventName, (event) => {
    event.preventDefault();
    dropZone.classList.add("is-dragging");
  });
}

for (const eventName of ["dragleave", "drop"]) {
  dropZone.addEventListener(eventName, (event) => {
    event.preventDefault();
    dropZone.classList.remove("is-dragging");
  });
}

dropZone.addEventListener("drop", (event) => inspectDrop(event.dataTransfer));
window.addEventListener("unload", () => {
  for (const url of previewUrls) URL.revokeObjectURL(url);
});
