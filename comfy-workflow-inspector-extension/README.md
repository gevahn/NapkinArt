# ComfyUI Workflow Inspector

A Chrome Manifest V3 side-panel extension that inspects local files and webpage images for embedded ComfyUI metadata. Files are parsed locally and are never uploaded by the inspector.

## Supported formats

- PNG `tEXt`, `zTXt`, and `iTXt` chunks, including the standard `workflow` and `prompt` fields
- WebP EXIF metadata used by ComfyUI and compatible custom nodes
- FLAC Vorbis comments
- Saved workflow JSON and API-format prompt JSON
- ComfyUI `.latent` files and safetensors `__metadata__` headers

The inspector distinguishes a UI workflow graph from an API prompt, follows sampler connections to display positive and negative text prompts, summarizes node/link counts and node types, shows raw metadata, and can copy or export recovered JSON.

## Load it in Chrome

1. Open `chrome://extensions`.
2. Enable **Developer mode**.
3. Choose **Load unpacked**.
4. Select this `comfy-workflow-inspector-extension` folder.
5. Pin the extension and click its icon to open the persistent side panel.
6. Drag an image directly from the current webpage into the panel, or choose one or more local files.

No build step is required. The side panel permission is granted at install time. When a remote webpage image is dropped, Chrome asks for access only to that image's site; access to all sites is not granted up front.

## Test

With Node.js 20 or newer:

```powershell
npm test
```

## Current scope

The first release focuses on the most common ComfyUI carriers. JPEG, AVIF, MP3, Ogg/Opus, MP4, and WebM metadata are not parsed yet; the parser router is intentionally small so those can be added without changing the popup UI.
