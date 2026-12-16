# ComfyUI-SHARP-Gaussian-Stereo

A standalone ComfyUI custom-node package for generating a 3D Gaussian Splat from a single photograph or previewing an existing Gaussian Splat in an interactive stereo viewer.

![SHARP Gaussian Stereo Preview interface](docs/images/preview-ui.jpg)


## What it does

The package can run Apple's [SHARP](https://github.com/apple/ml-sharp) model on a ComfyUI image, or accept an existing native ComfyUI `SPLAT` input / Gaussian Splat file for preview without running SHARP. Generated scenes can be exported as PLY, SPZ, or KSPLAT. The node provides native ComfyUI `IMAGE` and `SPLAT` outputs. The bundled viewer can display the result in stereo or mono, with controls for camera movement, splat size, and perceived depth.

SHARP is a **single-image view-synthesis model**, not a full scene-generation or multi-view reconstruction system. It infers a compact 3D representation from the information available in one photograph and is intended for small viewpoint changes around the source camera view.

## Features

- Standalone implementation: no runtime dependency on `ComfyUI-Sharp`, `ComfyUI-GeometryPack`, `comfy-env`, or `comfy-3d-viewers`.
- Automatic download of the official SHARP checkpoint from Apple's Hugging Face repository when it is not already installed.
- ComfyUI model management with FP16 as the default precision; `auto`, `bf16`, and `fp32` are also available.
- Interactive stereo viewer with Parallel and Toe-in camera modes, plus a centered mono view.
- Viewer-side controls for mouse mapping, Gaussian splat size, and perceived depth.
- PLY, SPZ, and KSPLAT export with configurable destinations and source-image-based filenames.
- A ComfyUI `IMAGE` output containing the initial mono view or side-by-side stereo pair captured directly from the browser viewer at the time of the run.
- A native ComfyUI `SPLAT` output containing the generated or supplied Gaussian data for further processing with compatible 3D/Gaussian Splat nodes.
- Direct preview of an existing native `SPLAT` input or PLY, SPLAT, KSPLAT, and SPZ file, bypassing SHARP inference.

## Installation

1. Clone or download this repository into `ComfyUI/custom_nodes/ComfyUI-SHARP-Gaussian-Stereo`.
2. Install the Python dependency if it is not already available in your ComfyUI environment:

   ```powershell
   .\python_embeded\python.exe -m pip install -r .\ComfyUI\custom_nodes\ComfyUI-SHARP-Gaussian-Stereo\requirements.txt
   ```

   Run the command from the ComfyUI portable root. If you use a different installation layout, use that installation's Python executable and repository path.
3. Restart ComfyUI.
4. Add **SHARP Gaussian Stereo Preview**. For image-to-splat generation, add **(Down)Load SHARP Model**, connect its `model_config` output, and connect a single `IMAGE` input. On first use, the loader downloads the SHARP checkpoint from [`apple/Sharp`](https://huggingface.co/apple/Sharp) unless it is already present in a registered `models/sharp` directory.
5. To preview an existing Gaussian Splat instead, enable **Use SPLAT as input** and connect a native `SPLAT` input or enter a file path in `splat_path`. This mode bypasses the SHARP model and does not require the model loader.

The checkpoint is approximately 2.7 GB. It is not included in this repository.

### Requirements

- A working ComfyUI installation with a CUDA-capable GPU and its supported PyTorch build.
- A ComfyUI Core version that includes the native Gaussian `SPLAT` type and Gaussian Splat nodes.
- NumPy (normally already present in ComfyUI).
- `huggingface_hub` for downloading the checkpoint; it is listed in `requirements.txt`.

FP16 is the default precision and is recommended for a balance of visual quality, speed, and GPU memory use. The optional `auto`, `bf16`, and `fp32` settings are available for comparison or hardware-specific needs; memory use and performance depend on the selected precision, ComfyUI configuration, and available GPU memory. The package does not bundle Python, PyTorch, CUDA, or model weights.

## Example workflow

An example ComfyUI workflow is provided at [`workflow/gaussian-stereo-workflow.json`](workflow/gaussian-stereo-workflow.json). Load it into ComfyUI to see how the model loader, image input, and stereo preview node are connected.

The preview node currently processes one image or SPLAT item per run (batch size 1). Its `IMAGE` output is captured from the browser viewer after the scene is loaded (the viewer uses a temporary PLY preview even when the exported file is SPZ or KSPLAT, or when the source is a native SPLAT/file), so the ComfyUI browser tab must remain open during execution. The `IMAGE` output reflects the viewer settings at the time of that run; later interactive changes do not modify the already-returned image. If the browser tab is suspended and the initial capture times out, the node logs a warning and completes normally: Image mode returns the source image as a fallback, while SPLAT-file mode returns a 1×1 black placeholder. The `SPLAT` output is preserved in both cases. Connect it to any ComfyUI image-processing or save node. The separate `SPLAT` output exposes the Gaussian data itself and can be connected to compatible 3D/Gaussian Splat nodes; it is available whether or not file export is enabled.

## Node inputs

### (Down)Load SHARP Model

| Input | Description |
| --- | --- |
| **Precision** | `auto`, `bf16`, `fp16` (default), or `fp32`. FP16 is the recommended default; `auto` delegates precision selection to ComfyUI. |

### SHARP Gaussian Stereo Preview

**Outputs:**
- `IMAGE` — the initial viewer composition (mono image or side-by-side stereo pair), captured from the same browser canvas composition used by Save to Disk and Copy to Clipboard.
- `SPLAT` — the generated or passed-through Gaussian data in ComfyUI's native SPLAT format, ready to connect to compatible Gaussian Splat nodes (for example, further processing or conversion to other 3D file formats).

| Input | Description |
| --- | --- |
| **Use SPLAT as input** | Disabled by default. When off, the node uses `IMAGE` + `model` and runs SHARP. When enabled, SHARP is bypassed and the node previews a connected `SPLAT` input or a file specified by `splat_path`. If both a `SPLAT` input and a path are provided, the connected input takes priority. |
| **model** *(optional)* | Connect the `model_config` output from **(Down)Load SHARP Model** when using Image mode. Not required in SPLAT mode. |
| **image** *(optional)* | One ComfyUI `IMAGE` input for Image mode. Batch size must be 1. |
| **splat** *(optional)* | Native ComfyUI `SPLAT` input. Used only when **Use SPLAT as input** is enabled. |
| **splat_path** *(optional)* | Path to an existing PLY, SPLAT, KSPLAT, or SPZ file. Relative paths are searched in ComfyUI `input`, `output`, and `temp`; any existing file can be loaded by its absolute path, regardless of its location. This is a fallback: a connected `SPLAT` input takes priority. |
| **save_to_output** | Disabled by default. In Image mode, enable it to write an exported Gaussian Splat file. In SPLAT mode, the input is previewed directly and this export setting is ignored. |
| **format** | `ply` (default), `spz`, or `ksplat`. PLY stores the Gaussian attributes as floating-point values; SPZ and KSPLAT are more compact and quantize some attributes. |
| **save_path** | Destination folder (used when `save_to_output` is enabled). Empty saves directly to `ComfyUI/output`; a relative path such as `renders/SHARP` is created inside `output`; a drive-qualified absolute path such as `D:\Renders\SHARP` is used as-is. |
| **image_path** *(optional)* | A source image path or filename in Image mode. The exported file uses its basename without the original extension. If omitted, the node generates sequential names such as `gaussian_splat_00001.ply`, `gaussian_splat_00002.ply`, and so on. |
| **focal_length_mm** | Image mode only. SHARP camera focal length in millimeters. Default: `30.0`. This is used during 3D reconstruction and changes the geometry predicted by SHARP; changing it requires running the preview node again. |
| **extrinsics** and **intrinsics** *(optional)* | Connect both to provide the source camera matrices. When supplied together, their camera parameters are used instead of the focal-length value above. |

If the selected mode has no source connected or specified, the node still executes and displays a reminder in the viewer instead of failing validation. In Image mode, connect `IMAGE` (and the SHARP model); in SPLAT mode, connect `SPLAT` or provide `splat_path`. The unused source is ignored when switching modes.

**Perceived Depth Scale** is an additional, viewer-side alternative for changing the visible depth in real time without running SHARP again. It does not replace or restrict `focal_length_mm`: use the focal-length input when you want SHARP to perform the camera-based reconstruction with a different focal length, then run the node again to export a newly reconstructed Gaussian scene. Use Perceived Depth Scale when you want a quick visual adjustment of the already-generated scene.

## Viewer controls

### Main controls

| Control | Description |
| --- | --- |
| **Enable Stereo Preview** | Switches between two-eye stereo and a single centered mono view. |
| **Stereo Mode** | `Parallel` keeps both camera directions parallel; `Toe-in` turns them inward toward a shared convergence point. |
| **Cross-eyed / Parallel** | Adjusts or reverses the stereo baseline. Default intensity: `+30%` toward Parallel. Negative values reverse the left-right order for cross-eyed viewing. |
| **Save to Disk** | Saves a screenshot of the current viewer image to ComfyUI output. |
| **Copy to Clipboard** | Copies the current viewer image to the clipboard. |
| **Reset View** | Smoothly returns the camera to its initial view. |

### Advanced Controls (Experimental)

The advanced controls are arranged in several compact rows:

| Control | Description |
| --- | --- |
| **Swap Mouse Buttons** | Off by default: left mouse button rotates/orbits the view and right mouse button pans. Enable it to reverse those actions. |
| **Splat Size Scale** | Changes the rendered size of the Gaussian splats without changing their centers or the camera position. Default: `1.0`. |
| **Perceived Depth Scale** | Applies a radial transform to Gaussian centers around the camera's initial position. Values below `1.00×` reduce perceived depth; values above `1.00×` increase it. `1.00×` is neutral. |
| **Reference Depth** | Selects a depth percentile from `P0` to `P100` for Dolly Zoom. The viewer samples up to 100,000 Gaussian centers in front of the initial camera and precomputes all 101 percentile values once after loading. The displayed number is the selected depth in scene units. |
| **Dolly Zoom** | Moves the camera forward or backward while adjusting the field of view to approximately preserve the apparent size of the selected reference depth. `0%` is neutral; positive values move forward and widen the FOV, while negative values move backward and narrow it. Forward travel is limited by the available distance to the orbit target and 80% of the remaining distance to the selected reference depth. Reverse travel is limited to 2 times the current camera-to-target distance (so the resulting distance cannot exceed 3 times its current value), with a second limit that prevents the compensated FOV from narrowing below 0.5°. |
| **FOV Adjustment** | Adds an independent field-of-view offset, combined with the Dolly Zoom compensation. |
| **Reset buttons** | Each reset button restores its associated slider to its default value. |

Perceived Depth Scale is a viewer-side geometric adjustment for real-time changes. It does not rerun SHARP or change the model's predicted depth. It preserves the angular direction of Gaussian centers from the initial camera position while scaling their distance from that point. For a camera-based change to the reconstructed geometry, use the preview node's **focal_length_mm** input and run inference again; both controls are available for their different purposes.

Dolly Zoom is a separate, bidirectional camera effect. Positive values move the camera forward; negative values move it backward. The reference-depth slider uses a percentile rather than a linear distance scale, so its 101 positions remain useful when a scene contains a wide range of depths. The percentile distribution is calculated once when a PLY is loaded; it is not recalculated while moving the sliders. Dolly Zoom is a perspective approximation: it compensates the field of view for the camera's forward or backward movement, but cannot keep every object at the selected depth perfectly fixed when the selected depth represents a broad or irregular group of splats. The existing FOV Adjustment remains available and is applied together with this compensation.

### Export naming and temporary preview cleanup

The **save_to_output** toggle controls whether the Gaussian Splat export is written. When disabled, the node still runs SHARP and creates the internal temporary PLY required by the browser viewer and `IMAGE` output, but does not create an exported PLY, SPZ, or KSPLAT file. The format and destination settings are ignored for file export while this toggle is disabled.

The **format** selector controls the exported file extension: `.ply`, `.spz`, or `.ksplat`. PLY stores the Gaussian attributes as floating-point values. SPZ and KSPLAT use ComfyUI Core's own Gaussian Splat serializers and are more compact, with quantization of some attributes. SHARP itself outputs degree-0 color only, so these formats do not discard higher-order SH data from this model.

When saving is enabled, the **save_path** field controls the destination folder:

- Empty: save directly to ComfyUI's `output` directory.
- Relative path: create and use that folder inside `output`, for example `renders/SHARP`.
- Drive-qualified absolute path: save to that location, for example `D:\Renders\SHARP`.

When **image_path** is connected or filled in, only its filename is used. For example, `D:\Images\portrait.png` produces `portrait.ply`, `portrait.spz`, or `portrait.ksplat`, depending on the selected format. If the name already exists, the node appends `_0001`, `_0002`, and so on. If `image_path` is empty, the node uses sequential names such as `gaussian_splat_00001.ply`, `gaussian_splat_00002.ply`, and so on. The sequence is tracked independently for each extension, so existing `.spz` or `.ksplat` files do not affect PLY numbering, and vice versa.

The browser viewer currently loads PLY. When saving is disabled, SPZ or KSPLAT is selected, or a PLY is saved outside ComfyUI's served folders, the node creates a temporary PLY only for the viewer and `IMAGE` capture. After a successful subsequent inference, the previous temporary preview PLY from that same node is removed. Cleanup is limited to files tracked by that node; it does not clear ComfyUI's shared `temp` directory or remove files created by other nodes. Exported files are not removed by this cleanup.

## Input guidance and model limitations

SHARP was designed for **photorealistic view synthesis from a single photograph**, with an emphasis on high-quality nearby views rather than unrestricted navigation.

For the most predictable results, start with a clear, photo-like image that contains useful perspective, texture, and visible boundaries between objects. This is practical guidance based on the model's stated target and architecture, not a guarantee for every image.

Keep the following limitations in mind:

- **Nearby views only:** the model is intended to support natural viewpoint shifts around the source camera. It is not designed for walking around a scene, full 360-degree exploration, or viewing the scene from far-away positions.
- **Depth is inferred, not measured:** a single image does not uniquely determine 3D structure. The predicted spatial relationships are estimates and should not be treated as ground-truth geometry or measurements.
- **Reflective and transparent surfaces:** Apple's paper specifically identifies these as difficult cases for monocular depth estimation and view synthesis.
- **Complex boundaries and fine structures:** the paper notes depth ambiguity around object boundaries and in complex structures such as foliage; these regions can produce visual artifacts when viewed from a new angle.
- **Stylized artwork:** the model's stated goal and training/evaluation focus are photorealistic images. The upstream paper does not establish equivalent performance on illustrations, anime, paintings, or heavily stylized images, so results on those inputs should be considered less predictable rather than a supported use case.
- **Unseen content:** SHARP estimates a 3D representation from the visible photograph. It should not be expected to reconstruct hidden surfaces or invent a complete environment beyond the source image.
- **Single-image input:** this integration accepts one image per run; batches larger than one are not supported.

For further detail on the method and its evaluation, see the [SHARP paper (ICLR 2026)](https://openreview.net/forum?id=yx3g4sF70y) and [Apple's project page](https://apple.github.io/ml-sharp/).

## Model download and license

The SHARP checkpoint is downloaded from the official [`apple/Sharp` Hugging Face repository](https://huggingface.co/apple/Sharp). Model weights are not redistributed here.

**Important:** the checkpoint is governed by Apple's [Apple Machine Learning Research Model License Agreement](LICENSES/APPLE-MODEL-LICENSE.txt). The license restricts use to the defined Research Purposes and excludes commercial exploitation, product development, and use in a commercial product or service. Read the full agreement before downloading or using the weights.

The SHARP architecture files retain Apple's copyright and license notices. The ComfyUI integration adapted from ComfyUI-Sharp is distributed under GPL-3.0. Third-party components and their licenses are listed in [`LICENSES/THIRD_PARTY_NOTICES.md`](LICENSES/THIRD_PARTY_NOTICES.md) and [`UPSTREAM_SOURCES.md`](UPSTREAM_SOURCES.md).

## Related Projects

- [ComfyUI-SHARP-VR-Video](https://github.com/jerg-git/ComfyUI-SHARP-VR-Video) — a fork of this project focused on processing video frames in batches and generating side-by-side stereoscopic video for VR.

## Acknowledgements and upstream projects

- [Apple SHARP](https://github.com/apple/ml-sharp) — model architecture, weights, and research.
- [ComfyUI-Sharp](https://github.com/PozzettiAndrea/ComfyUI-Sharp) — ComfyUI integration source adapted for this standalone package.
- [comfy-3d-viewers](https://github.com/PozzettiAndrea/comfy-3d-viewers) — viewer integration source.
- [gsplat.js](https://github.com/dylanebert/gsplat.js) — Gaussian Splat rendering library.

This repository includes the required notices and license texts. It does not claim authorship of the upstream model or third-party viewer components.


