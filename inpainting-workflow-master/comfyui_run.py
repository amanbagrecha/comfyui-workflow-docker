import csv
import json
import os
import random
import shutil
import time
import uuid
from pathlib import Path
from functools import wraps
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Optional

import click
import requests


IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff"}
DEFAULT_COMFY_INPUT_ROOT = Path("input")
DEFAULT_COMFY_OUTPUT_ROOT = Path("output")
IMAGE_NODE_TYPES = {"LoadImage", "Image Load"}
MASK_NODE_TYPES = {"LoadImage", "LoadImageMask", "Image Load"}
STEAL_STALE_S = int(os.environ.get("STEAL_STALE_S", "900"))
STEAL_POLL_S = 5.0
FRAME_ATTEMPTS = max(1, int(os.environ.get("COMFY_FRAME_ATTEMPTS", "3")))
SAVE_NODE_SUFFIX_BY_ID = {
    "54": "comfyui_newsky",
    "59": "comfyui_carremoved",
}


def timer(func):
    """Decorator that prints execution time after function completes."""

    @wraps(func)
    def wrapper(*args, **kwargs):
        start_time = time.time()
        result = func(*args, **kwargs)
        elapsed_time = time.time() - start_time
        print(f"[TIMER] {func.__name__} completed in {elapsed_time:.2f}s")
        return result

    return wrapper


@click.command()
@click.option(
    "--workflow-json",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    required=True,
)
@click.option(
    "--input-dir",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    required=True,
)
@click.option(
    "--mask",
    "mask_path",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    required=True,
)
@click.option(
    "--output-dir",
    type=click.Path(path_type=Path),
    default=Path("comfy_outputs"),
    show_default=True,
)
@click.option("--server", default="http://127.0.0.1:8188", show_default=True)
@click.option("--workers", default=3, show_default=True)
@click.option("--overwrite", is_flag=True)
@click.option(
    "--image-node-id",
    default="91",
    show_default=True,
    help="Main image node (LoadImage or WAS Image Load)",
)
@click.option(
    "--reference-image-node-id",
    default="96",
    show_default=True,
    help="Optional reference image node to set to the same image as --image-node-id",
)
@click.option(
    "--mask-node-id",
    default="34",
    show_default=True,
    help="Static mask node (LoadImage / LoadImageMask / WAS Image Load)",
)
@click.option(
    "--sam3-mask-dir",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    default=None,
    help="Directory containing per-image SAM3 mask PNGs",
)
@click.option(
    "--sam3-mask-node-id",
    default="",
    help="Per-image SAM3 mask node ID (LoadImage / LoadImageMask / WAS Image Load)",
)
@click.option(
    "--sky-csv",
    type=click.Path(dir_okay=False, path_type=Path),
    default=None,
    help="CSV with image_id,has_sky columns from sky_classify.py. "
         "Images absent from CSV default to has_sky=True.",
)
@click.option(
    "--nosky-workflow-json",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Workflow JSON to use for images where has_sky=False.",
)
@click.option("--poll-s", default=1.0, show_default=True)
@click.option("--timeout-s", default=1800, show_default=True)
@click.option(
    "--comfy-input-root",
    type=click.Path(file_okay=False, path_type=Path),
    default=DEFAULT_COMFY_INPUT_ROOT,
    show_default=True,
)
@click.option(
    "--comfy-output-root",
    type=click.Path(file_okay=False, path_type=Path),
    default=DEFAULT_COMFY_OUTPUT_ROOT,
    show_default=True,
)
@click.option(
    "--steal-root",
    type=click.Path(file_okay=False, path_type=Path),
    default=None,
    help="Shared run directory. When set, GPUs that finish their own frames "
         "inpaint the remaining frames of slower GPUs in the same run.",
)
def main(
    workflow_json: Path,
    input_dir: Path,
    mask_path: Path,
    output_dir: Path,
    server: str,
    workers: int,
    overwrite: bool,
    image_node_id: str,
    reference_image_node_id: str,
    mask_node_id: str,
    sam3_mask_dir: Optional[Path],
    sam3_mask_node_id: str,
    sky_csv: Optional[Path],
    nosky_workflow_json: Optional[Path],
    poll_s: float,
    timeout_s: int,
    comfy_input_root: Path,
    comfy_output_root: Path,
    steal_root: Optional[Path],
):
    """Batch-run a ComfyUI workflow via HTTP API.

    This workflow expects:
      - main image at node `image_node_id`
      - static mask image at node `mask_node_id`
      - optional per-image SAM3 mask at node `sam3_mask_node_id`

    Supports standard LoadImage nodes and WAS "Image Load" nodes.
    """

    server = server.rstrip("/")
    input_dir = input_dir.resolve()
    comfy_input_root = comfy_input_root.resolve()
    comfy_output_root = comfy_output_root.resolve()
    mask_path = mask_path.resolve()
    sam3_mask_dir = sam3_mask_dir.resolve() if sam3_mask_dir else None
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if bool(sam3_mask_dir) != bool(sam3_mask_node_id):
        raise click.ClickException(
            "--sam3-mask-dir and --sam3-mask-node-id must be used together"
        )

    try:
        output_subdir = output_dir.relative_to(comfy_output_root).as_posix()
    except ValueError as exc:
        raise click.ClickException(
            f"--output-dir must be inside {comfy_output_root}: {output_dir}"
        ) from exc
    output_path_value = output_subdir if output_subdir else "."

    # Load sky classification map: filename -> has_sky bool
    # Default True (safe fallback — never silently skip sky for unknown images)
    sky_map: dict[str, bool] = {}
    if sky_csv and sky_csv.exists():
        with open(sky_csv, newline="") as f:
            for row in csv.DictReader(f):
                sky_map[row["image_id"]] = row["has_sky"].strip().lower() == "true"
        has_count = sum(1 for v in sky_map.values() if v)
        click.echo(
            f"sky_csv={sky_csv} loaded: {len(sky_map)} images "
            f"({has_count} sky, {len(sky_map)-has_count} no-sky)"
        )

    # Read workflow JSON (either raw prompt dict OR wrapper with {"nodes": ...})
    def _load_prompt_template(path: Path) -> dict:
        raw = json.loads(path.read_text(encoding="utf-8"))
        tmpl = raw["nodes"] if isinstance(raw, dict) and isinstance(raw.get("nodes"), dict) else raw
        if not isinstance(tmpl, dict):
            raise click.ClickException(
                f"Workflow JSON must be a dict or contain a top-level 'nodes' dict: {path}"
            )
        return tmpl

    wf_raw = json.loads(workflow_json.read_text(encoding="utf-8"))
    prompt_template = (
        wf_raw["nodes"]
        if isinstance(wf_raw, dict) and isinstance(wf_raw.get("nodes"), dict)
        else wf_raw
    )
    if not isinstance(prompt_template, dict):
        raise click.ClickException(
            "Workflow JSON must be a dict or contain a top-level 'nodes' dict"
        )

    nosky_prompt_template: Optional[dict] = None
    if nosky_workflow_json:
        nosky_prompt_template = _load_prompt_template(nosky_workflow_json)
        click.echo(f"nosky_workflow={nosky_workflow_json}")

    def _validate_node_type(node_id: str, allowed_types: set[str], label: str):
        if node_id not in prompt_template:
            raise click.ClickException(
                f"{label} node-id {node_id} not found in workflow"
            )
        class_type = str(prompt_template[node_id].get("class_type", ""))
        if class_type not in allowed_types:
            allowed = ", ".join(sorted(allowed_types))
            raise click.ClickException(
                f"Node {node_id} ({label}) has unsupported class_type '{class_type}'. "
                f"Expected one of: {allowed}"
            )

    _validate_node_type(image_node_id, IMAGE_NODE_TYPES, "image")
    if reference_image_node_id:
        _validate_node_type(
            reference_image_node_id, IMAGE_NODE_TYPES, "reference-image"
        )
    _validate_node_type(mask_node_id, MASK_NODE_TYPES, "mask")
    if sam3_mask_node_id:
        _validate_node_type(sam3_mask_node_id, MASK_NODE_TYPES, "sam3-mask")

    def _get_save_node_ids(tmpl: dict) -> list[str]:
        ids = sorted(
            [
                node_id
                for node_id, node in tmpl.items()
                if isinstance(node, dict) and node.get("class_type") == "Image Save"
            ],
            key=lambda node_id: int(node_id) if str(node_id).isdigit() else str(node_id),
        )
        if not ids:
            raise click.ClickException("No 'Image Save' node found in workflow")
        return ids

    save_node_ids = _get_save_node_ids(prompt_template)
    nosky_save_node_ids = _get_save_node_ids(nosky_prompt_template) if nosky_prompt_template else []

    def _save_suffix(node_id: str, idx: int) -> str:
        if node_id in SAVE_NODE_SUFFIX_BY_ID:
            return SAVE_NODE_SUFFIX_BY_ID[node_id]
        if idx == 0:
            return "comfyui"
        return f"comfyui_{node_id}"

    # List input images
    images = sorted(
        [
            p
            for p in input_dir.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        ]
    )
    if not images:
        raise click.ClickException(f"No images found in: {input_dir}")

    def _to_comfy_input_name(local_path: Path) -> str:
        try:
            return local_path.resolve().relative_to(comfy_input_root).as_posix()
        except ValueError as exc:
            raise click.ClickException(
                f"Path must be inside {comfy_input_root}: {local_path}"
            ) from exc

    def _set_image_path(
        prompt: dict, node_id: str, file_path: Path, label: str
    ) -> None:
        node = prompt[node_id]
        class_type = str(node.get("class_type", ""))
        inputs = node.setdefault("inputs", {})

        if class_type in {"LoadImage", "LoadImageMask"}:
            inputs["image"] = _to_comfy_input_name(file_path)
            return

        if class_type == "Image Load":
            inputs["image_path"] = str(file_path)
            inputs.setdefault("RGBA", "false")
            inputs.setdefault("filename_text_extension", "true")
            return

        raise click.ClickException(
            f"Unsupported class_type '{class_type}' for {label} node {node_id}"
        )

    click.echo(
        f"main_image_node={image_node_id} class={prompt_template[image_node_id].get('class_type')}"
    )
    if reference_image_node_id:
        click.echo(
            f"reference_image_node={reference_image_node_id} class={prompt_template[reference_image_node_id].get('class_type')}"
        )
    click.echo(
        f"fixed_mask_node={mask_node_id} class={prompt_template[mask_node_id].get('class_type')} path={mask_path}"
    )
    if sam3_mask_dir:
        click.echo(
            f"sam3_mask_node={sam3_mask_node_id} class={prompt_template[sam3_mask_node_id].get('class_type')} dir={sam3_mask_dir}"
        )

    # Per-image worker
    @timer
    def _run_one(img_path: Path, has_sky: Optional[bool] = None, out_dir: Optional[Path] = None) -> str:
        if has_sky is None:
            has_sky = sky_map.get(img_path.name, True)
        out_dir = out_dir or output_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path_value = out_dir.relative_to(comfy_output_root).as_posix() or "."
        if not has_sky and nosky_prompt_template is not None:
            active_template = nosky_prompt_template
            active_save_ids = nosky_save_node_ids
        else:
            active_template = prompt_template
            active_save_ids = save_node_ids

        # Clone the prompt dict (deep-ish copy) so threads don't fight
        prompt = json.loads(json.dumps(active_template))

        _set_image_path(prompt, image_node_id, img_path, "main image")
        if reference_image_node_id:
            _set_image_path(
                prompt, reference_image_node_id, img_path, "reference image"
            )
        _set_image_path(prompt, mask_node_id, mask_path, "fixed mask")

        if sam3_mask_dir and sam3_mask_node_id:
            rel = img_path.relative_to(input_dir)
            sam3_mask_path = sam3_mask_dir / rel.with_suffix(".png")
            if not sam3_mask_path.exists():
                raise FileNotFoundError(
                    f"SAM3 mask not found for {img_path.name}: {sam3_mask_path}"
                )
            _set_image_path(prompt, sam3_mask_node_id, sam3_mask_path, "sam3 mask")

        expected_outputs = []
        for idx, node_id in enumerate(active_save_ids):
            save_inputs = prompt[node_id].setdefault("inputs", {})
            save_prefix = f"{img_path.stem}_{_save_suffix(node_id, idx)}"
            save_inputs["output_path"] = out_path_value
            save_inputs["filename_prefix"] = save_prefix
            save_inputs["overwrite_mode"] = "prefix_as_filename"

            extension = str(save_inputs.get("extension", "jpg")).lstrip(".") or "jpg"
            expected_outputs.append(out_dir / f"{save_prefix}.{extension}")

        if all(p.exists() for p in expected_outputs) and not overwrite:
            return f"SKIP {img_path.name} (exists)"

        # Submit prompt
        client_id = str(uuid.uuid4())
        r = requests.post(
            f"{server}/prompt", json={"prompt": prompt, "client_id": client_id}
        )
        r.raise_for_status()
        prompt_id = r.json()["prompt_id"]

        # Poll history until completed
        t0 = time.time()
        entry = None
        while True:
            h = requests.get(f"{server}/history/{prompt_id}")
            h.raise_for_status()
            hist = h.json()
            entry = hist.get(prompt_id)
            status = (entry or {}).get("status", {})
            if status.get("completed"):
                break
            if status.get("status_str") == "error":
                detail = ""
                for msg in status.get("messages", []):
                    if isinstance(msg, (list, tuple)) and len(msg) == 2 and msg[0] == "execution_error":
                        info = msg[1] or {}
                        detail = f"{info.get('node_type', '')}: {info.get('exception_message', '')}".strip()
                raise RuntimeError(
                    f"ComfyUI reported an error for prompt_id={prompt_id} ({img_path.name}): {detail or 'see ComfyUI log'}"
                )
            if time.time() - t0 > timeout_s:
                raise TimeoutError(
                    f"Timed out waiting for prompt_id={prompt_id} for {img_path.name}"
                )
            time.sleep(poll_s)

        missing = [str(p) for p in expected_outputs if not p.exists()]
        if missing:
            raise RuntimeError(
                f"Prompt completed but expected output file(s) not found for {img_path.name}: {', '.join(missing)}"
            )

        if len(expected_outputs) == 1:
            return f"OK   {img_path.name} -> {expected_outputs[0].name}"
        out_names = ", ".join(p.name for p in expected_outputs)
        return f"OK   {img_path.name} -> {out_names}"

    def _run_retry(img_path: Path, **kwargs) -> str:
        for attempt in range(1, FRAME_ATTEMPTS + 1):
            try:
                return _run_one(img_path, **kwargs)
            except Exception as e:
                if attempt == FRAME_ATTEMPTS:
                    raise
                click.echo(f"RETRY {img_path.name} (attempt {attempt} of {FRAME_ATTEMPTS} failed: {e})", err=True)
                time.sleep(5 * attempt)

    def _expected_names(stem: str, has_sky: bool) -> list[str]:
        if not has_sky and nosky_prompt_template is not None:
            tmpl, ids = nosky_prompt_template, nosky_save_node_ids
        else:
            tmpl, ids = prompt_template, save_node_ids
        names = []
        for idx, node_id in enumerate(ids):
            ext = str(tmpl[node_id].get("inputs", {}).get("extension", "jpg")).lstrip(".") or "jpg"
            names.append(f"{stem}_{_save_suffix(node_id, idx)}.{ext}")
        return names

    if steal_root is None:
        failures = []
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(_run_retry, p): p for p in images}
            for fut in as_completed(futs):
                p = futs[fut]
                try:
                    click.echo(fut.result())
                except Exception as e:
                    message = f"FAIL {p.name}: {e}"
                    click.echo(message, err=True)
                    failures.append(message)

        if failures:
            raise click.ClickException(
                f"{len(failures)} of {len(images)} image(s) failed in ComfyUI stage"
            )
        return

    steal_root = steal_root.resolve()
    claims_dir = steal_root / "claims"
    peers_dir = steal_root / "peers"
    claims_dir.mkdir(parents=True, exist_ok=True)
    peers_dir.mkdir(parents=True, exist_ok=True)
    session = f"{os.uname().nodename}:{os.getpid()}:{output_dir.name}"

    def _claim(stem: str) -> bool:
        try:
            fd = os.open(str(claims_dir / stem), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            return False
        with os.fdopen(fd, "w") as fh:
            fh.write(session)
        return True

    def _release(stem: str) -> None:
        try:
            (claims_dir / stem).unlink()
        except FileNotFoundError:
            pass

    def _done(stem: str, has_sky: bool, out_dir: Path) -> bool:
        return all((out_dir / n).exists() for n in _expected_names(stem, has_sky))

    descriptor = {
        "batch": output_dir.name,
        "input_dir": str(input_dir),
        "output_dir": str(output_dir),
        "sky_csv": str(sky_csv.resolve()) if sky_csv and sky_csv.exists() else "",
    }
    tmp_desc = peers_dir / f".{output_dir.name}.json.tmp"
    tmp_desc.write_text(json.dumps(descriptor), encoding="utf-8")
    os.replace(tmp_desc, peers_dir / f"{output_dir.name}.json")

    peer_sky_cache: dict[str, dict[str, bool]] = {}
    steal_failed: set[str] = set()

    def _peer_sky(peer: dict) -> dict[str, bool]:
        key = peer["batch"]
        if key not in peer_sky_cache:
            m: dict[str, bool] = {}
            if peer.get("sky_csv") and Path(peer["sky_csv"]).exists():
                with open(peer["sky_csv"], newline="") as f:
                    for row in csv.DictReader(f):
                        m[row["image_id"]] = row["has_sky"].strip().lower() == "true"
            peer_sky_cache[key] = m
        return peer_sky_cache[key]

    def _peer_images(peer: dict) -> list[Path]:
        d = Path(peer["input_dir"])
        if not d.is_dir():
            return []
        return sorted(p for p in d.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)

    def _next_steal() -> Optional[tuple[dict, Path]]:
        best = None
        for desc_path in sorted(peers_dir.glob("*.json")):
            try:
                peer = json.loads(desc_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if peer.get("batch") == output_dir.name:
                continue
            open_imgs = [
                p for p in _peer_images(peer)
                if p.stem not in steal_failed and not (claims_dir / p.stem).exists()
            ]
            if open_imgs and (best is None or len(open_imgs) > len(best[1])):
                best = (peer, open_imgs)
        if best is None:
            return None
        peer, open_imgs = best
        for img in reversed(open_imgs):
            if _claim(img.stem):
                return peer, img
        return _next_steal()

    def _run_stolen(peer: dict, img: Path) -> str:
        has_sky = _peer_sky(peer).get(img.name, True)
        peer_out = Path(peer["output_dir"])
        if _done(img.stem, has_sky, peer_out):
            return f"SKIP {img.name} (exists in {peer['batch']})"
        link_dir = comfy_input_root / "_steal" / peer["batch"]
        link_dir.mkdir(parents=True, exist_ok=True)
        local = link_dir / img.name
        if not local.exists():
            try:
                os.link(img, local)
            except OSError:
                shutil.copy2(img, local)
        scratch = comfy_output_root / "_steal" / peer["batch"]
        msg = _run_one(local, has_sky=has_sky, out_dir=scratch)
        peer_out.mkdir(parents=True, exist_ok=True)
        for name in _expected_names(img.stem, has_sky):
            src = scratch / name
            if src.exists():
                try:
                    os.replace(src, peer_out / name)
                except OSError:
                    shutil.move(str(src), str(peer_out / name))
        try:
            local.unlink()
        except OSError:
            pass
        return f"{msg} [stolen from {peer['batch']}]"

    failures = []
    delegated: list[Path] = []
    for img in images:
        has_sky = sky_map.get(img.name, True)
        if _done(img.stem, has_sky, output_dir) and not overwrite:
            _claim(img.stem)
            click.echo(f"SKIP {img.name} (exists)")
            continue
        if not _claim(img.stem):
            delegated.append(img)
            continue
        try:
            click.echo(_run_retry(img))
        except Exception as e:
            message = f"FAIL {img.name}: {e}"
            click.echo(message, err=True)
            failures.append(message)

    helped = 0
    while True:
        task = _next_steal()
        if task is None:
            break
        peer, img = task
        try:
            click.echo(_run_stolen(peer, img))
            helped += 1
        except Exception as e:
            steal_failed.add(img.stem)
            _release(img.stem)
            if len(steal_failed) >= FRAME_ATTEMPTS:
                click.echo(f"STEAL-FAIL {img.name} from {peer['batch']}: {e}; stopping help", err=True)
                break
            click.echo(f"STEAL-FAIL {img.name} from {peer['batch']}: {e}; left to its owner", err=True)
    if helped:
        click.echo(f"helped other GPUs with {helped} frame(s)")

    while delegated:
        still = []
        for img in delegated:
            has_sky = sky_map.get(img.name, True)
            if _done(img.stem, has_sky, output_dir):
                continue
            claim = claims_dir / img.stem
            stale = not claim.exists() or (time.time() - claim.stat().st_mtime) > STEAL_STALE_S
            if stale:
                _release(img.stem)
                _claim(img.stem)
                try:
                    click.echo(_run_retry(img) + " [taken back]")
                except Exception as e:
                    message = f"FAIL {img.name}: {e}"
                    click.echo(message, err=True)
                    failures.append(message)
                continue
            still.append(img)
        delegated = still
        if delegated:
            time.sleep(STEAL_POLL_S)

    if failures:
        raise click.ClickException(
            f"{len(failures)} of {len(images)} image(s) failed in ComfyUI stage"
        )

if __name__ == "__main__":
    main()
