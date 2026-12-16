"""Modified ComfyUI node integration based on ComfyUI-Sharp (GPL-3.0).

ComfyUI node backend for the standalone Gaussian Stereo Preview extension.

The camera inputs retain the established custom socket type names
EXTRINSICS and INTRINSICS for workflow compatibility. They are not STRING inputs.
"""

import base64
import math
import ntpath
import os
import re
from pathlib import Path
import threading
import time
import uuid

import numpy as np
import torch
from PIL import Image
from io import BytesIO

from aiohttp import web
from server import PromptServer

import folder_paths


_TEMP_PLY_BY_NODE = {}
_TEMP_PLY_LOCK = threading.Lock()
_CAPTURE_LOCK = threading.Lock()
_PENDING_CAPTURES = {}
_CAPTURE_TIMEOUT_SECONDS = 120


async def _receive_capture(request):
    run_id = request.query.get("run_id", "")
    if not run_id:
        return web.json_response({"error": "Missing run_id"}, status=400)

    with _CAPTURE_LOCK:
        pending = _PENDING_CAPTURES.get(run_id)
    if pending is None:
        return web.json_response({"error": "Unknown or expired capture request"}, status=404)

    try:
        payload = await request.json()
        if payload.get("error"):
            raise RuntimeError(str(payload["error"]))
        data_url = payload.get("image", "")
        if not isinstance(data_url, str) or not data_url.startswith("data:image/png;base64,"):
            raise ValueError("Expected a PNG data URL")
        encoded = data_url.split(",", 1)[1]
        image_bytes = base64.b64decode(encoded, validate=True)
        if not image_bytes or len(image_bytes) > 64 * 1024 * 1024:
            raise ValueError("PNG payload is empty or exceeds the 64 MB limit")
        if not image_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
            raise ValueError("Invalid PNG data")

        with _CAPTURE_LOCK:
            current = _PENDING_CAPTURES.get(run_id)
            if current is None:
                return web.json_response({"error": "Capture request expired"}, status=410)
            current["image_bytes"] = image_bytes
            current["event"].set()
        return web.json_response({"received": True})
    except Exception as exc:
        with _CAPTURE_LOCK:
            current = _PENDING_CAPTURES.get(run_id)
            if current is not None:
                current["error"] = str(exc)
                current["event"].set()
        return web.json_response({"error": str(exc)}, status=400)


# Register the upload endpoint once when this custom-node module is imported.
try:
    PromptServer.instance.routes.post("/sharp_gaussian_stereo/capture")(_receive_capture)
except Exception as _route_error:
    # ComfyUI may reload custom-node modules during development. Avoid making a
    # duplicate-route warning fatal; the existing route remains registered.
    print(f"[Gaussian Stereo] Capture route registration note: {_route_error}")


class GaussianStereoPreview:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "ply_path": ("STRING", {
                    "default": "",
                    "multiline": False,
                    "tooltip": "Path to a Gaussian Splatting PLY file inside ComfyUI input, output, or temp.",
                }),
            },
            "optional": {
                # Keep the established camera socket identifiers for compatibility.
                "extrinsics": ("EXTRINSICS",),
                "intrinsics": ("INTRINSICS",),
            },
        }

    RETURN_TYPES = ()
    FUNCTION = "preview"
    CATEGORY = "utils/preview"
    OUTPUT_NODE = True

    @staticmethod
    def _allowed_roots():
        roots = []
        for getter in (
            folder_paths.get_input_directory,
            folder_paths.get_output_directory,
            folder_paths.get_temp_directory,
        ):
            try:
                roots.append(Path(getter()).resolve())
            except Exception:
                pass
        return roots

    @classmethod
    def _resolve_ply_path(cls, raw_path):
        value = str(raw_path or "").strip().strip('"')
        if not value:
            raise ValueError("PLY path is empty")
        candidate = Path(value).expanduser()
        roots = cls._allowed_roots()
        candidates = [candidate] if candidate.is_absolute() else [root / candidate for root in roots]
        for item in candidates:
            try:
                path = item.resolve(strict=True)
            except (OSError, RuntimeError):
                continue
            if (path.is_file() and path.suffix.lower() == ".ply"
                    and any(path == root or root in path.parents for root in roots)):
                return path
        raise ValueError(
            "PLY file was not found inside ComfyUI input, output, or temp directories: "
            f"{value}"
        )

    @staticmethod
    def _to_builtin(value):
        """Convert common matrix containers (numpy arrays/tuples) to JSON-like lists."""
        if value is None:
            return None
        if hasattr(value, "tolist"):
            value = value.tolist()
        if isinstance(value, (list, tuple)):
            return [GaussianStereoPreview._to_builtin(item) for item in value]
        # Convert numpy and other numeric scalar types without importing numpy.
        if hasattr(value, "item"):
            value = value.item()
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)):
            number = float(value)
            if not math.isfinite(number):
                raise ValueError("Camera matrices must contain only finite numbers")
            return number
        raise ValueError(f"Unsupported camera matrix value: {type(value).__name__}")

    @classmethod
    def _validate_matrix(cls, value, name, rows, cols):
        if value is None:
            return None
        matrix = cls._to_builtin(value)
        if (not isinstance(matrix, list) or len(matrix) != rows or
                any(not isinstance(row, list) or len(row) != cols for row in matrix)):
            raise ValueError(f"{name} must be a {rows}x{cols} matrix")
        return matrix

    @classmethod
    def IS_CHANGED(cls, ply_path, extrinsics=None, intrinsics=None):
        try:
            path = cls._resolve_ply_path(ply_path)
            stat = path.stat()
            # Include camera values so changes to connected upstream nodes trigger refresh.
            return repr((path, stat.st_mtime_ns, stat.st_size, extrinsics, intrinsics))
        except Exception:
            return float("nan")

    def preview(self, ply_path, extrinsics=None, intrinsics=None):
        try:
            path = self._resolve_ply_path(ply_path)
            extrinsics_data = self._validate_matrix(extrinsics, "extrinsics", 4, 4)
            intrinsics_data = self._validate_matrix(intrinsics, "intrinsics", 3, 3)
            size_mb = path.stat().st_size / (1024 * 1024)

            ui_data = {
                "ply_file": [str(path)],
                "filename": [path.name],
                "file_size_mb": [round(size_mb, 2)],
            }
            if extrinsics_data is not None:
                ui_data["extrinsics"] = [extrinsics_data]
            if intrinsics_data is not None:
                ui_data["intrinsics"] = [intrinsics_data]
            return {"ui": ui_data, "result": ()}
        except Exception as exc:
            return {"ui": {"error": [str(exc)]}, "result": ()}


class SharpGaussianStereoPreview(GaussianStereoPreview):
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "use_splat_input": ("BOOLEAN", {
                    "default": False,
                    "tooltip": (
                        "When disabled, use IMAGE + SHARP to generate a Gaussian Splat. "
                        "When enabled, bypass SHARP and preview the connected SPLAT input; "
                        "if it is not connected, Splat Path is used instead. If both are "
                        "provided, the connected SPLAT input takes priority."
                    ),
                }),
                "focal_length_mm": ("FLOAT", {
                    "default": 30.0, "min": 0.0, "max": 500.0, "step": 0.1,
                    "tooltip": (
                        "Image mode only. SHARP camera focal length in millimeters. Changes the "
                        "reconstructed geometry and requires a new inference. "
                        "Perceived Depth Scale provides a real-time viewer-side alternative."
                    ),
                }),
                "save_to_output": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Image mode only: save the generated Gaussian Splat file. This setting is ignored when Use SPLAT as input is enabled.",
                }),
                "format": (["ply", "spz", "ksplat"], {
                    "default": "ply",
                    "tooltip": (
                        "Choose the exported file format. PLY stores floating-point "
                        "attributes; SPZ and KSPLAT are more compact and quantize attributes."
                    ),
                }),
                "save_path": ("STRING", {
                    "default": "",
                    "multiline": False,
                    "tooltip": (
                        "Destination folder. Empty saves to ComfyUI/output. A relative "
                        "path is created inside output; a drive-qualified absolute path "
                        "is used as-is."
                    ),
                }),
            },
            "optional": {
                "model": ("SHARP_MODEL_CONFIG",),
                "image": ("IMAGE",),
                "splat": ("SPLAT",),
                "image_path": ("STRING", {
                    "default": "",
                    "multiline": False,
                    "tooltip": (
                        "Optional source image path or filename. Its basename is used "
                        "for the exported Gaussian file in Image mode."
                    ),
                }),
                "splat_path": ("STRING", {
                    "default": "",
                    "multiline": False,
                    "tooltip": (
                        "Optional Gaussian Splat file path used when Use SPLAT as input "
                        "is enabled and no SPLAT input is connected. Supports PLY, SPLAT, "
                        "KSPLAT, and SPZ files. Absolute paths may point anywhere; relative "
                        "paths are searched in ComfyUI input, output, and temp."
                    ),
                }),
                "extrinsics": ("EXTRINSICS",),
                "intrinsics": ("INTRINSICS",),
            },
            "hidden": {"unique_id": "UNIQUE_ID"},
        }

    RETURN_TYPES = ("IMAGE", "SPLAT")
    RETURN_NAMES = ("image", "splat")
    FUNCTION = "run"
    CATEGORY = "utils/preview"
    OUTPUT_NODE = True

    @classmethod
    def IS_CHANGED(cls, use_splat_input=False, focal_length_mm=30.0, save_to_output=False,
                   format="ply", save_path="", model=None, image=None, splat=None,
                   image_path="", splat_path="", extrinsics=None, intrinsics=None,
                   unique_id=None):
        return float("nan")

    @staticmethod
    def _resolve_save_directory(raw_path):
        output_root = Path(folder_paths.get_output_directory()).resolve()
        value = str(raw_path or "").strip().strip('"')
        if not value:
            directory = output_root
        else:
            drive, _ = ntpath.splitdrive(value)
            if drive:
                if not ntpath.isabs(value):
                    raise ValueError(
                        f"Save path has a drive letter but is not absolute: {value}"
                    )
                directory = Path(value).expanduser().resolve()
            else:
                # A path without a drive is always relative to ComfyUI/output.
                relative_value = value.lstrip("\\/").replace("\\", os.sep)
                directory = (output_root / relative_value).resolve()
                if directory != output_root and output_root not in directory.parents:
                    raise ValueError("Relative save_path must remain inside ComfyUI/output")
        directory.mkdir(parents=True, exist_ok=True)
        if not directory.is_dir():
            raise NotADirectoryError(f"Save path is not a directory: {directory}")
        return directory

    @staticmethod
    def _source_stem(image_path):
        value = str(image_path or "").strip().strip('"')
        if value:
            basename = ntpath.basename(value.replace("/", "\\"))
            stem = ntpath.splitext(basename)[0]
            stem = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", stem).strip(" .")
            if stem:
                return stem
        return None

    @staticmethod
    def _reserve_unique_path(directory, stem, extension):
        """Atomically reserve a non-existing output filename."""
        suffix = f".{extension.lstrip('.')}"
        for index in range(1_000_000):
            filename = stem if index == 0 else f"{stem}_{index:04d}"
            candidate = directory / f"{filename}{suffix}"
            try:
                descriptor = os.open(candidate, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError:
                continue
            os.close(descriptor)
            return candidate
        raise FileExistsError(f"Could not find an available filename for {stem}{suffix}")

    @staticmethod
    def _reserve_sequential_path(directory, prefix, extension):
        """Atomically reserve the next numbered export filename."""
        suffix = f".{extension.lstrip('.')}"
        for index in range(1, 1_000_000):
            filename = f"{prefix}_{index:05d}"
            candidate = directory / f"{filename}{suffix}"
            try:
                descriptor = os.open(candidate, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError:
                continue
            os.close(descriptor)
            return candidate
        raise FileExistsError(f"Could not find an available sequential filename for {prefix}{suffix}")

    @classmethod
    def _is_inside_comfy_roots(cls, path):
        resolved = Path(path).resolve()
        return any(resolved == root or root in resolved.parents for root in cls._allowed_roots())

    @staticmethod
    def _to_comfy_splat(gaussians):
        """Convert SHARP's activated Gaussians to ComfyUI's native SPLAT type."""
        try:
            from comfy_api.latest import Types
        except ImportError as exc:
            raise RuntimeError(
                "This ComfyUI version does not expose the native SPLAT type. "
                "Update ComfyUI to a version that includes Gaussian Splat nodes."
            ) from exc

        from .sharp.color_space import linearRGB2sRGB

        positions = gaussians.mean_vectors.to(dtype=torch.float32)
        scales = gaussians.singular_values.to(dtype=torch.float32)
        rotations = gaussians.quaternions.to(dtype=torch.float32)
        opacities = gaussians.opacities.to(dtype=torch.float32).unsqueeze(-1)

        # ComfyUI SPLAT stores base colour as degree-0 spherical harmonics.
        # SHARP provides linear RGB, so convert it to sRGB before encoding SH DC.
        srgb = linearRGB2sRGB(gaussians.colors.to(dtype=torch.float32))
        sh_dc = (srgb - 0.5) / math.sqrt(1.0 / (4.0 * math.pi))
        sh = sh_dc.unsqueeze(-2)

        return Types.SPLAT(positions, scales, rotations, opacities, sh)

    @staticmethod
    def _write_selected_format(gaussians, format_name, focal_length_px, image_shape, output_path):
        from .sharp.gaussians import save_ply

        if format_name == "ply":
            save_ply(gaussians, focal_length_px, image_shape, output_path)
            return

        # Reuse the serializers shipped with ComfyUI Core's Create 3D File (from Splat)
        # node, so the exported SPZ/KSPLAT files follow ComfyUI's own format implementation.
        try:
            from comfy_extras.nodes_gaussian_splat import SplatToFile3D
            writer = SplatToFile3D.FORMAT_WRITERS[format_name]
        except (ImportError, AttributeError, KeyError) as exc:
            raise RuntimeError(
                f"ComfyUI Core does not provide the '{format_name}' Gaussian Splat serializer. "
                "Update ComfyUI to a version that includes Create 3D File (from Splat)."
            ) from exc

        from .sharp.color_space import linearRGB2sRGB
        positions = gaussians.mean_vectors.flatten(0, 1)
        scales = gaussians.singular_values.flatten(0, 1)
        rotations = gaussians.quaternions.flatten(0, 1)
        opacities = gaussians.opacities.flatten(0, 1).reshape(-1, 1)
        srgb = linearRGB2sRGB(gaussians.colors.flatten(0, 1))
        sh_dc = (srgb - 0.5) / math.sqrt(1.0 / (4.0 * math.pi))
        sh = sh_dc.unsqueeze(1)
        payload = writer(positions, scales, rotations, opacities, sh)
        if not isinstance(payload, (bytes, bytearray, memoryview)) or not payload:
            raise RuntimeError(f"ComfyUI Core returned an invalid {format_name.upper()} payload")
        with open(output_path, "wb") as file:
            file.write(payload)

    @staticmethod
    def _track_preview_temp(node_id, preview_path):
        node_key = str(node_id)
        temp_root = Path(folder_paths.get_temp_directory()).resolve()
        with _TEMP_PLY_LOCK:
            previous = _TEMP_PLY_BY_NODE.get(node_key)
            if previous is not None and Path(previous).resolve() != Path(preview_path).resolve():
                try:
                    previous_resolved = Path(previous).resolve()
                    if (previous_resolved.parent == temp_root
                            and previous_resolved.name.startswith("gaussian_stereo_preview_")
                            and previous_resolved.suffix.lower() == ".ply"):
                        previous_resolved.unlink(missing_ok=True)
                except OSError as cleanup_error:
                    print(f"[Gaussian Stereo] Could not remove previous temp PLY {previous}: {cleanup_error}")
            _TEMP_PLY_BY_NODE[node_key] = Path(preview_path)

    @staticmethod
    def _clear_preview_temp(node_id):
        node_key = str(node_id)
        temp_root = Path(folder_paths.get_temp_directory()).resolve()
        with _TEMP_PLY_LOCK:
            previous = _TEMP_PLY_BY_NODE.pop(node_key, None)
            if previous is not None:
                try:
                    previous_resolved = Path(previous).resolve()
                    if (previous_resolved.parent == temp_root
                            and previous_resolved.name.startswith("gaussian_stereo_preview_")
                            and previous_resolved.suffix.lower() == ".ply"):
                        previous_resolved.unlink(missing_ok=True)
                except OSError as cleanup_error:
                    print(f"[Gaussian Stereo] Could not remove previous temp PLY {previous}: {cleanup_error}")

    @staticmethod
    def _send_capture_request(run_id, node_id, path, extrinsics_data, intrinsics_data,
                              average_color=None):
        PromptServer.instance.send_sync("sharp_gaussian_capture_request", {
            "run_id": run_id,
            "node_id": str(node_id),
            "ply_file": str(path),
            "filename": path.name,
            "extrinsics": extrinsics_data,
            "intrinsics": intrinsics_data,
            "average_color": average_color,
        })

    @staticmethod
    def _decode_capture(image_bytes):
        with Image.open(BytesIO(image_bytes)) as pil_image:
            rgb = pil_image.convert("RGB")
            array = np.asarray(rgb, dtype=np.uint8).copy()
        tensor = torch.from_numpy(array).to(dtype=torch.float32).div_(255.0)
        return tensor.unsqueeze(0)

    @classmethod
    def _resolve_splat_path(cls, raw_path):
        value = str(raw_path or "").strip().strip('"')
        if not value:
            raise ValueError("Splat Path is empty")
        candidate = Path(value).expanduser()
        roots = cls._allowed_roots()
        is_absolute = candidate.is_absolute()
        candidates = [candidate] if is_absolute else [root / candidate for root in roots]
        supported = {".ply", ".splat", ".ksplat", ".spz"}
        for item in candidates:
            try:
                path = item.resolve(strict=True)
            except (OSError, RuntimeError):
                continue
            if not path.is_file() or path.suffix.lower() not in supported:
                continue
            # Absolute paths are intentionally unrestricted. Relative paths remain
            # confined to ComfyUI's standard input/output/temp search locations.
            if is_absolute or any(path == root or root in path.parents for root in roots):
                return path
        if is_absolute:
            raise ValueError(
                "Splat file was not found or has an unsupported format "
                f"(supported: PLY, SPLAT, KSPLAT, SPZ): {value}"
            )
        raise ValueError(
            "Relative splat file was not found inside ComfyUI input, output, or temp directories "
            f"(supported: PLY, SPLAT, KSPLAT, SPZ): {value}"
        )

    @staticmethod
    def _load_splat_file(path):
        """Load a native ComfyUI SPLAT from a supported Gaussian Splat file."""
        try:
            from comfy_api.latest import Types
            from comfy_extras.nodes_gaussian_splat import _GAUSSIAN_PARSERS, _detect_splat_format
        except (ImportError, AttributeError) as exc:
            raise RuntimeError(
                "This ComfyUI version does not expose the native Gaussian Splat file parsers. "
                "Update ComfyUI Core to a version with Get Splat support."
            ) from exc

        data = Path(path).read_bytes()
        file_format = Path(path).suffix.lower().lstrip(".")
        parser = _GAUSSIAN_PARSERS.get(file_format)
        if parser is None:
            file_format = _detect_splat_format(data)
            parser = _GAUSSIAN_PARSERS[file_format]
        positions, scales, rotations, opacities, sh = parser(data)
        to_tensor = lambda value: torch.from_numpy(np.ascontiguousarray(value)).float()
        return Types.SPLAT(
            to_tensor(positions).unsqueeze(0),
            to_tensor(scales).unsqueeze(0),
            to_tensor(rotations).unsqueeze(0),
            to_tensor(opacities).reshape(1, -1, 1),
            to_tensor(sh).unsqueeze(0),
        )

    @staticmethod
    def _empty_splat():
        from comfy_api.latest import Types
        return Types.SPLAT(
            torch.empty((1, 0, 3), dtype=torch.float32),
            torch.empty((1, 0, 3), dtype=torch.float32),
            torch.empty((1, 0, 4), dtype=torch.float32),
            torch.empty((1, 0, 1), dtype=torch.float32),
            torch.empty((1, 0, 1, 3), dtype=torch.float32),
        )

    @staticmethod
    def _write_splat_preview_ply(splat, output_path):
        try:
            from comfy_extras.nodes_gaussian_splat import SplatToFile3D, _real_len
            writer = SplatToFile3D.FORMAT_WRITERS["ply"]
        except (ImportError, AttributeError, KeyError) as exc:
            raise RuntimeError(
                "ComfyUI Core does not provide the Gaussian SPLAT-to-PLY serializer. "
                "Update ComfyUI to a version with Create 3D File (from Splat)."
            ) from exc
        if not hasattr(splat, "positions") or splat.positions.ndim != 3:
            raise ValueError("SPLAT input must be a native ComfyUI Gaussian SPLAT object")
        if splat.positions.shape[0] != 1:
            raise ValueError("Gaussian Stereo Preview currently supports one SPLAT item per run")
        end = _real_len(splat, 0)
        payload = writer(
            splat.positions[0, :end], splat.scales[0, :end],
            splat.rotations[0, :end], splat.opacities[0, :end],
            splat.sh[0, :end],
        )
        if not isinstance(payload, (bytes, bytearray, memoryview)) or not payload:
            raise RuntimeError("ComfyUI Core returned an invalid PLY preview")
        with open(output_path, "wb") as file:
            file.write(payload)

    @staticmethod
    def _send_status_message(node_id, message):
        PromptServer.instance.send_sync("sharp_gaussian_status_request", {
            "node_id": str(node_id), "message": str(message)
        })

    def _return_missing_source(self, unique_id, message):
        if unique_id is not None:
            self._send_status_message(unique_id, message)
        return {
            "ui": {"status_message": [message], "save_to_output": [False]},
            "result": (
                torch.zeros((1, 1, 1, 3), dtype=torch.float32),
                self._empty_splat(),
            ),
        }

    def _run_splat_preview(self, splat, unique_id, extrinsics=None, intrinsics=None):
        if unique_id is None:
            raise RuntimeError("ComfyUI did not provide the preview node ID; cannot request the browser capture")
        if getattr(splat, "positions", None) is None:
            raise ValueError("Invalid SPLAT input: missing Gaussian positions")
        extrinsics_data = self._validate_matrix(extrinsics, "extrinsics", 4, 4)
        intrinsics_data = self._validate_matrix(intrinsics, "intrinsics", 3, 3)
        temp_directory = Path(folder_paths.get_temp_directory()).resolve()
        temp_directory.mkdir(parents=True, exist_ok=True)
        preview_path = self._reserve_unique_path(
            temp_directory, f"gaussian_stereo_preview_{int(time.time() * 1000)}", "ply"
        )
        try:
            self._write_splat_preview_ply(splat, preview_path)
            self._track_preview_temp(unique_id, preview_path)
            run_id = uuid.uuid4().hex
            capture_event = threading.Event()
            pending = {"event": capture_event, "image_bytes": None, "error": None}
            with _CAPTURE_LOCK:
                _PENDING_CAPTURES[run_id] = pending
            try:
                self._send_capture_request(run_id, unique_id, preview_path, extrinsics_data, intrinsics_data)
                capture_timed_out = not capture_event.wait(_CAPTURE_TIMEOUT_SECONDS)
                if capture_timed_out:
                    print(
                        "[Gaussian Stereo] WARNING: Browser capture timed out after "
                        f"{_CAPTURE_TIMEOUT_SECONDS} seconds. The viewer may be suspended in a background tab. "
                        "Continuing with a 1x1 black IMAGE placeholder; the SPLAT output is preserved."
                    )
                    output_image = torch.zeros((1, 1, 1, 3), dtype=torch.float32)
                else:
                    if pending["error"]:
                        raise RuntimeError(f"Browser capture failed: {pending['error']}")
                    if not pending["image_bytes"]:
                        raise RuntimeError("Browser capture completed without returning an image")
                    output_image = self._decode_capture(pending["image_bytes"])
            finally:
                with _CAPTURE_LOCK:
                    _PENDING_CAPTURES.pop(run_id, None)

            ui_data = {
                "ply_file": [str(preview_path)],
                "filename": [preview_path.name],
                "file_size_mb": [round(preview_path.stat().st_size / (1024 * 1024), 2)],
                "save_to_output": [False],
                "source": ["splat"],
            }
            if extrinsics_data is not None:
                ui_data["extrinsics"] = [extrinsics_data]
            if intrinsics_data is not None:
                ui_data["intrinsics"] = [intrinsics_data]
            return {"ui": ui_data, "result": (output_image, splat)}
        except Exception:
            preview_path.unlink(missing_ok=True)
            raise

    def run(self, use_splat_input=False, focal_length_mm=30.0, save_to_output=False,
            format="ply", save_path="", model=None, image=None, splat=None,
            image_path="", splat_path="", extrinsics=None, intrinsics=None,
            unique_id=None):
        if use_splat_input:
            # A connected SPLAT input always wins over the fallback file path.
            source_splat = splat if splat is not None else None
            if source_splat is None and str(splat_path or "").strip():
                source_splat = self._load_splat_file(self._resolve_splat_path(splat_path))
            if source_splat is None:
                return self._return_missing_source(
                    unique_id, "Connect a SPLAT input or specify a file path in Splat Path."
                )
            return self._run_splat_preview(source_splat, unique_id, extrinsics, intrinsics)

        if image is None:
            return self._return_missing_source(
                unique_id, "Connect an IMAGE input to generate Gaussian Splats."
            )
        if model is None:
            return self._return_missing_source(
                unique_id, "Connect a SHARP model and an IMAGE input to generate Gaussian Splats."
            )
        if getattr(image, "ndim", None) != 4:
            raise ValueError("Expected IMAGE tensor with shape [B,H,W,C]")
        if image.shape[0] != 1:
            raise ValueError("SHARP Gaussian Stereo Preview currently supports one image per run")
        if unique_id is None:
            raise RuntimeError("ComfyUI did not provide the preview node ID; cannot request the browser capture")

        format_name = str(format or "ply").strip().lower()
        if format_name not in ("ply", "spz", "ksplat"):
            raise ValueError(f"Unsupported Gaussian Splat format: {format_name}")
        save_export = bool(save_to_output)
        if save_export and format_name != "ply":
            try:
                from comfy_extras.nodes_gaussian_splat import SplatToFile3D
                if format_name not in SplatToFile3D.FORMAT_WRITERS:
                    raise KeyError(format_name)
            except (ImportError, AttributeError, KeyError) as exc:
                raise RuntimeError(
                    f"ComfyUI Core does not provide the '{format_name}' Gaussian Splat serializer. "
                    "Update ComfyUI to a version that includes Create 3D File (from Splat)."
                ) from exc

        output_path = None
        if save_export:
            output_directory = self._resolve_save_directory(save_path)
            output_stem = self._source_stem(image_path)
            if output_stem is None:
                output_path = self._reserve_sequential_path(
                    output_directory, "gaussian_splat", format_name
                )
            else:
                output_path = self._reserve_unique_path(output_directory, output_stem, format_name)
        run_id = uuid.uuid4().hex
        capture_event = threading.Event()
        pending = {"event": capture_event, "image_bytes": None, "error": None}
        with _CAPTURE_LOCK:
            _PENDING_CAPTURES[run_id] = pending

        export_completed = False
        try:
            from .sharp_inference import run_sharp_inference
            from .sharp.gaussians import save_ply

            gaussians, focal_px, image_shape, sharp_extrinsics, sharp_intrinsics = run_sharp_inference(
                model_config=model,
                image=image,
                focal_length_mm=focal_length_mm,
                extrinsics=extrinsics,
                intrinsics=intrinsics,
            )
            if save_export:
                self._write_selected_format(
                    gaussians, format_name, focal_px, image_shape, output_path
                )
                if not output_path.is_file() or output_path.stat().st_size == 0:
                    raise RuntimeError(f"The {format_name.upper()} export was not written correctly")
                export_completed = True

            extrinsics_data = self._validate_matrix(sharp_extrinsics, "extrinsics", 4, 4)
            intrinsics_data = self._validate_matrix(sharp_intrinsics, "intrinsics", 3, 3)

            # The browser viewer currently consumes PLY. For SPZ/KSPLAT exports,
            # and for PLY files outside ComfyUI's served folders, create a temporary
            # PLY solely for preview/canvas capture.
            if save_export and format_name == "ply" and self._is_inside_comfy_roots(output_path):
                preview_path = self._resolve_ply_path(str(output_path))
                self._clear_preview_temp(unique_id)
            else:
                temp_directory = Path(folder_paths.get_temp_directory()).resolve()
                temp_directory.mkdir(parents=True, exist_ok=True)
                preview_path = self._reserve_unique_path(
                    temp_directory,
                    f"gaussian_stereo_preview_{int(time.time() * 1000)}",
                    "ply",
                )
                try:
                    save_ply(gaussians, focal_px, image_shape, preview_path)
                except Exception:
                    preview_path.unlink(missing_ok=True)
                    raise
                self._track_preview_temp(unique_id, preview_path)

            # Ask the browser viewer to load the PLY and capture its initial
            # composed canvas. The node waits on a worker thread, not the aiohttp loop.
            average_color = None
            if image.shape[-1] >= 3:
                average_color = (
                    image[0, ..., :3].detach().to(dtype=torch.float32)
                    .mean(dim=(0, 1)).clamp_(0.0, 1.0).cpu().tolist()
                )
            self._send_capture_request(
                run_id, unique_id, preview_path, extrinsics_data, intrinsics_data,
                average_color=average_color,
            )
            output_splat = self._to_comfy_splat(gaussians)
            capture_timed_out = not capture_event.wait(_CAPTURE_TIMEOUT_SECONDS)
            if capture_timed_out:
                print(
                    "[Gaussian Stereo] WARNING: Browser capture timed out after "
                    f"{_CAPTURE_TIMEOUT_SECONDS} seconds. The viewer may be suspended in a background tab. "
                    "Continuing with the source IMAGE as a fallback; the generated SPLAT output is preserved."
                )
                output_image = image[..., :3].to(dtype=torch.float32).contiguous()
            else:
                if pending["error"]:
                    raise RuntimeError(f"Browser capture failed: {pending['error']}")
                if not pending["image_bytes"]:
                    raise RuntimeError("Browser capture completed without returning an image")
                output_image = self._decode_capture(pending["image_bytes"])
            ui_data = {
                "ply_file": [str(preview_path)],
                "filename": [preview_path.name],
                "file_size_mb": [round(preview_path.stat().st_size / (1024 * 1024), 2)],
                "save_to_output": [save_export],
            }
            if save_export:
                ui_data.update({
                    "output_file": [str(output_path)],
                    "output_filename": [output_path.name],
                    "output_file_size_mb": [round(output_path.stat().st_size / (1024 * 1024), 2)],
                    "format": [format_name],
                })
            if extrinsics_data is not None:
                ui_data["extrinsics"] = [extrinsics_data]
            if intrinsics_data is not None:
                ui_data["intrinsics"] = [intrinsics_data]
            return {"ui": ui_data, "result": (output_image, output_splat)}
        except Exception:
            # Remove partial exports, but keep a completed export if browser capture fails.
            if output_path is not None and not export_completed:
                try:
                    output_path.unlink(missing_ok=True)
                except OSError:
                    pass
            raise
        finally:
            with _CAPTURE_LOCK:
                _PENDING_CAPTURES.pop(run_id, None)


from .sharp_model import LoadSharpModel

NODE_CLASS_MAPPINGS = {
    "LoadSharpModel": LoadSharpModel,
    "SharpGaussianStereoPreview": SharpGaussianStereoPreview,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "LoadSharpModel": "(Down)Load SHARP Model",
    "SharpGaussianStereoPreview": "SHARP Gaussian Stereo Preview",
}
