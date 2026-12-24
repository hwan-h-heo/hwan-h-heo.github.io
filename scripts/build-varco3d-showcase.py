#!/usr/bin/env python3
"""Build VARCO 3D community geometry-to-texture showcase media."""

from __future__ import annotations

import argparse
import io
import json
import math
import ssl
import subprocess
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps

try:
    import certifi
except ImportError:
    certifi = None


SITE_ORIGIN = "https://3d.varco.ai"
API_ENDPOINT = f"{SITE_ORIGIN}/api/trpc/task"
SHOWCASE_MODEL = "varco-3d-3.0-preview"
CANVAS_SIZE = (1920, 1080)
FPS = 30
DEFAULT_SCENE_LAYOUT = (1, 1, 1, 1, 1, 1)
SCENE_SECONDS = {2: 2.4, 1: 3.5}
SCENE_TRANSITION_SECONDS = 0.2
TILE_SIZE = 760
TILE_GAP_X = 32
GRID_Y = 190
PORTFOLIO_COVER_ID = "2e3c9227-51ed-4b2c-9fbc-4a8863bf6922"  # Bronze Red Dragon Bust
ACCENT = (53, 207, 255)
BACKGROUND_TOP = (7, 9, 11)
BACKGROUND_BOTTOM = (17, 20, 24)
USER_AGENT = "hwan-h-heo.io VARCO 3D showcase builder"
SSL_CONTEXT = ssl.create_default_context(cafile=certifi.where() if certifi else None)


def parse_args() -> argparse.Namespace:
    repository_root = Path(__file__).resolve().parents[1]
    default_assets = repository_root / "projects" / "varco3d" / "assets"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--layout",
        default=",".join(str(count) for count in DEFAULT_SCENE_LAYOUT),
        help="Comma-separated asset count per scene; supported scene sizes are 1 and 2.",
    )
    parser.add_argument("--request-limit", type=int, default=50)
    parser.add_argument("--asset-ids", nargs="+", help="Public Explore asset IDs in playback order.")
    parser.add_argument("--output", type=Path, default=default_assets / "community-showcase.mp4")
    parser.add_argument("--poster", type=Path, default=default_assets / "community-showcase-poster.webp")
    parser.add_argument("--manifest", type=Path, default=default_assets / "community-showcase.json")
    parser.add_argument(
        "--portfolio-cover",
        type=Path,
        help="Optional path for a deterministic mixed-state community cover.",
    )
    parser.add_argument(
        "--portfolio-cover-hover",
        type=Path,
        help="Optional path for the matching cover with texture and geometry sides reversed.",
    )
    parser.add_argument(
        "--cover-only",
        action="store_true",
        help="Build only --portfolio-cover without rebuilding the showcase video.",
    )
    return parser.parse_args()


def request_json(url: str) -> object:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=45, context=SSL_CONTEXT) as response:
        return json.load(response)


def absolute_asset_url(path: str) -> str:
    return urllib.parse.urljoin(f"{SITE_ORIGIN}/", path)


def request_task_data(method: str, payload: dict) -> dict:
    query = urllib.parse.urlencode({
        "batch": "1",
        "input": json.dumps({"0": payload}, separators=(",", ":")),
    })
    response = request_json(f"{API_ENDPOINT}.{method}?{query}")[0]
    if "error" in response:
        raise RuntimeError(f'VARCO 3D Explore request failed: {response["error"]["message"]}')
    return response["result"]["data"]


def shared_asset(item: dict) -> dict[str, str] | None:
    task = item.get("task") or {}
    output = task.get("output") or {}
    thumbnail = output.get("thumbnail")
    overlay_thumbnail = output.get("overlayThumbnail")
    if task.get("type") != "GENERATE_TEXTURED_MESH" or not task.get("isShared") or not thumbnail or not overlay_thumbnail:
        return None
    return {
        "id": task["id"],
        "title": str(task.get("title") or "Untitled").strip(),
        "creator": str(item.get("name") or ""),
        "sharedAt": task.get("sharedAt") or "",
        "model": (task.get("metadata") or {}).get("generationModel") or "",
        "license": task.get("license") or "",
        "thumbnail": absolute_asset_url(thumbnail),
        "overlayThumbnail": absolute_asset_url(overlay_thumbnail),
        "exploreUrl": f"{SITE_ORIGIN}/assets/{task['id']}",
    }


def is_showcase_asset(asset: dict[str, str]) -> bool:
    return asset["model"] == SHOWCASE_MODEL and asset["license"] == "CC0_1_0"


def fetch_shared_assets(request_limit: int, showcase_only: bool = False) -> list[dict[str, str]]:
    catalog = request_task_data("getSharedTasks", {
        "isFeaturedOnly": False,
        "limit": request_limit,
        "offset": 0,
        "sortBy": "sharedAt",
        "outputTypes": [],
    })
    selected = []
    seen_titles: set[str] = set()
    for item in catalog["tasks"]:
        asset = shared_asset(item)
        if asset is None or (showcase_only and not is_showcase_asset(asset)):
            continue
        title_key = asset["title"].casefold()
        if title_key in seen_titles:
            continue
        selected.append(asset)
        seen_titles.add(title_key)
    return selected


def fetch_recent_assets(count: int, request_limit: int) -> list[dict[str, str]]:
    selected = fetch_shared_assets(request_limit, showcase_only=True)

    if len(selected) < count:
        raise RuntimeError(f"Only found {len(selected)} public CC0 {SHOWCASE_MODEL} assets with both thumbnails; requested {count}.")
    return selected[:count]


def fetch_showcase_asset(asset_id: str) -> dict[str, str]:
    asset = shared_asset(request_task_data("getSharedTask", {"taskId": asset_id}))
    if asset is None or not is_showcase_asset(asset):
        raise ValueError(f"Asset {asset_id} must be a public CC0 {SHOWCASE_MODEL} mesh with both thumbnails.")
    return asset


def download_image(url: str) -> Image.Image:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=60, context=SSL_CONTEXT) as response:
        return Image.open(io.BytesIO(response.read())).convert("RGB")


def crop_tile(image: Image.Image, tile_size: int) -> Image.Image:
    return ImageOps.fit(
        image,
        (tile_size, tile_size),
        method=Image.Resampling.LANCZOS,
        centering=(0.5, 0.5),
    )


def mesh_view(geometry: Image.Image) -> tuple[float, float, float, float]:
    # The neutral Explore render is brighter than its floor and reflection.
    sample = geometry.convert("L").resize((256, 256), Image.Resampling.LANCZOS)
    bounds = sample.point(lambda value: 255 if value >= 90 else 0).getbbox() or (0, 0, 256, 256)
    left, top, right, bottom = bounds
    width, height = geometry.size
    mesh_width = (right - left) * width / 256
    mesh_height = (bottom - top) * height / 256
    center_x = (left + right) * width / 512
    center_y = (top + bottom) * height / 512
    aspect = CANVAS_SIZE[0] / CANVAS_SIZE[1]
    view_height = min(height, max(mesh_height, mesh_width / aspect) / 0.91)
    view_width = view_height * aspect
    view_left = center_x - view_width / 2
    view_top = max(0, min(center_y - view_height / 2, height - view_height))
    return view_left, view_top, view_left + view_width, view_top + view_height


def crop_mesh_view(image: Image.Image, view: tuple[float, float, float, float]) -> Image.Image:
    left, top, right, bottom = view
    width, height = image.size
    left_pad = max(0, math.ceil(-left))
    right_pad = max(0, math.ceil(right - width))
    if left_pad or right_pad:
        # Extend the studio backdrop at the sides of tall assets.
        expanded = Image.new("RGB", (width + left_pad + right_pad, height))
        expanded.paste(image, (left_pad, 0))
        for edge_x, pad, destination_x in ((0, left_pad, 0), (width - 1, right_pad, left_pad + width)):
            if pad:
                edge = image.crop((edge_x, 0, edge_x + 1, height)).filter(ImageFilter.GaussianBlur(12))
                expanded.paste(edge.resize((pad, height)), (destination_x, 0))
        image = expanded
    return image.resize(CANVAS_SIZE, Image.Resampling.LANCZOS, box=(left + left_pad, top, right + left_pad, bottom))


def download_asset_pair(asset: dict[str, str]) -> dict[str, object]:
    return {
        **asset,
        "geometryImage": download_image(asset["overlayThumbnail"]),
        "textureImage": download_image(asset["thumbnail"]),
    }


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        Path("/System/Library/Fonts/SFNS.ttf"),
        Path("/System/Library/Fonts/SFCompact.ttf"),
        Path("/System/Library/Fonts/SFNSMono.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
    ]
    if bold:
        candidates.insert(0, Path("/System/Library/Fonts/SFCompact.ttf"))
    for path in candidates:
        if path.exists():
            return ImageFont.truetype(str(path), size=size)
    return ImageFont.load_default()


FONT_TITLE = load_font(34, bold=True)
FONT_SUBTITLE = load_font(17)
FONT_LABEL_TWO = load_font(28, bold=True)
FONT_LABEL_SINGLE = load_font(31, bold=True)
FONT_META = load_font(14)
FONT_PAGE = load_font(16)


def vertical_gradient(size: tuple[int, int], top: tuple[int, int, int], bottom: tuple[int, int, int]) -> Image.Image:
    width, height = size
    image = Image.new("RGB", size)
    pixels = image.load()
    for y in range(height):
        amount = y / max(1, height - 1)
        color = tuple(round(top[channel] + (bottom[channel] - top[channel]) * amount) for channel in range(3))
        for x in range(width):
            pixels[x, y] = color
    return image


BACKGROUND = vertical_gradient(CANVAS_SIZE, BACKGROUND_TOP, BACKGROUND_BOTTOM)


def truncate_text(draw: ImageDraw.ImageDraw, value: str, font: ImageFont.ImageFont, max_width: int) -> str:
    if draw.textbbox((0, 0), value, font=font)[2] <= max_width:
        return value
    shortened = value
    while shortened and draw.textbbox((0, 0), f"{shortened}…", font=font)[2] > max_width:
        shortened = shortened[:-1]
    return f"{shortened.rstrip()}…"


def rounded_tile(image: Image.Image, tile_size: int) -> Image.Image:
    rounded = Image.new("RGBA", image.size, (0, 0, 0, 0))
    mask = Image.new("L", image.size, 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, tile_size - 1, tile_size - 1), radius=24, fill=255)
    rounded.paste(image.convert("RGBA"), (0, 0), mask)
    return rounded


def add_tile_label(image: Image.Image, title: str, tile_size: int) -> Image.Image:
    labeled = image.convert("RGBA")
    overlay = Image.new("RGBA", labeled.size, (0, 0, 0, 0))
    overlay_draw = ImageDraw.Draw(overlay)
    label_height = 104
    for offset in range(label_height):
        alpha = round(185 * (offset / label_height) ** 1.65)
        overlay_draw.line(
            (0, tile_size - label_height + offset, tile_size, tile_size - label_height + offset),
            fill=(2, 4, 6, alpha),
        )
    safe_title = truncate_text(overlay_draw, title, FONT_LABEL_TWO, tile_size - 64)
    overlay_draw.text((30, tile_size - 60), safe_title, fill=(244, 247, 250, 245), font=FONT_LABEL_TWO)
    return Image.alpha_composite(labeled, overlay)


def prepare_scenes(assets: list[dict[str, str]], layout: tuple[int, ...]) -> list[list[dict[str, object]]]:
    with ThreadPoolExecutor(max_workers=8) as executor:
        downloaded = list(executor.map(download_asset_pair, assets))
    scenes: list[list[dict[str, object]]] = []
    asset_index = 0
    for asset_count in layout:
        scene = []
        for asset in downloaded[asset_index:asset_index + asset_count]:
            metadata = {
                key: value
                for key, value in asset.items()
                if key not in {"geometryImage", "textureImage"}
            }
            geometry = asset["geometryImage"]
            texture = asset["textureImage"]
            if asset_count == 1:
                view = mesh_view(geometry)
                if texture.size != geometry.size:
                    texture = ImageOps.fit(texture, geometry.size, Image.Resampling.LANCZOS)
                geometry = crop_mesh_view(geometry, view)
                texture = crop_mesh_view(texture, view)
            else:
                geometry = rounded_tile(add_tile_label(crop_tile(geometry, TILE_SIZE), asset["title"], TILE_SIZE), TILE_SIZE)
                texture = rounded_tile(add_tile_label(crop_tile(texture, TILE_SIZE), asset["title"], TILE_SIZE), TILE_SIZE)
            scene.append({
                **metadata,
                "geometryTile": geometry,
                "textureTile": texture,
            })
        scenes.append(scene)
        asset_index += asset_count
    return scenes


def tile_position(index: int, asset_count: int, tile_size: int) -> tuple[int, int]:
    total_width = asset_count * tile_size + max(0, asset_count - 1) * TILE_GAP_X
    start_x = round((CANVAS_SIZE[0] - total_width) / 2)
    return start_x + index * (tile_size + TILE_GAP_X), GRID_Y


def draw_header(image: Image.Image, page_index: int, page_count: int) -> None:
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((64, 42, 102, 47), radius=3, fill=ACCENT)
    draw.text((64, 58), "RECENT COMMUNITY CREATIONS", font=FONT_TITLE, fill=(244, 247, 250))
    draw.text((64, 110), "VARCO 3D 3.0 PREVIEW  ·  GEOMETRY → TEXTURE", font=FONT_SUBTITLE, fill=(142, 151, 163))
    source = "3D.VARCO.AI/EXPLORE"
    source_width = draw.textbbox((0, 0), source, font=FONT_META)[2]
    draw.text((CANVAS_SIZE[0] - 64 - source_width, 64), source, font=FONT_META, fill=(142, 151, 163))
    page_label = f"{page_index + 1:02d} / {page_count:02d}"
    page_width = draw.textbbox((0, 0), page_label, font=FONT_PAGE)[2]
    draw.text((CANVAS_SIZE[0] - 64 - page_width, 102), page_label, font=FONT_PAGE, fill=ACCENT)


def smoothstep(value: float) -> float:
    bounded = max(0.0, min(1.0, value))
    return bounded * bounded * (3.0 - 2.0 * bounded)


def reveal_progress(local_time: float, tile_index: int) -> float:
    start = 0.22 + tile_index * 0.08
    return smoothstep((local_time - start) / 0.42)


def render_mesh_closeup(asset: dict[str, object], local_time: float) -> Image.Image:
    width, height = CANVAS_SIZE
    wipe = round(width * smoothstep((local_time - 1.15) / 0.8))
    frame = asset["geometryTile"].copy()
    if wipe > 0:
        frame.paste(asset["textureTile"].crop((0, 0, wipe, height)), (0, 0))

    draw = ImageDraw.Draw(frame)
    if 0 < wipe < width:
        draw.line((wipe, 0, wipe, height), fill=(205, 227, 232), width=2)
    draw.text((58, 42), "VARCO 3D 3.0 PREVIEW", font=FONT_SUBTITLE, fill=(237, 242, 244), stroke_width=1, stroke_fill=(16, 18, 21))
    title = truncate_text(draw, asset["title"], FONT_LABEL_SINGLE, width - 116)
    draw.text((58, height - 80), title, font=FONT_LABEL_SINGLE, fill=(244, 247, 250), stroke_width=1, stroke_fill=(16, 18, 21))
    return frame


def render_scene(scene_assets: list[dict[str, object]], scene_index: int, scene_count: int, local_time: float) -> Image.Image:
    if len(scene_assets) == 1:
        return render_mesh_closeup(scene_assets[0], local_time)
    frame = BACKGROUND.copy().convert("RGBA")
    draw_header(frame, scene_index, scene_count)
    asset_count = len(scene_assets)
    tile_size = TILE_SIZE

    for index, asset in enumerate(scene_assets):
        x, y = tile_position(index, asset_count, tile_size)
        geometry = asset["geometryTile"]
        texture = asset["textureTile"]
        frame.alpha_composite(geometry, (x, y))

        progress = reveal_progress(local_time, index)
        reveal_width = round(tile_size * progress)
        if reveal_width > 0:
            frame.alpha_composite(texture.crop((0, 0, reveal_width, tile_size)), (x, y))

        border = ImageDraw.Draw(frame)
        border.rounded_rectangle(
            (x, y, x + tile_size - 1, y + tile_size - 1),
            radius=24,
            outline=(255, 255, 255, 32),
            width=2,
        )
        if 0 < reveal_width < tile_size:
            edge_x = x + reveal_width
            border.rectangle((edge_x - 8, y + 2, edge_x + 8, y + tile_size - 3), fill=(53, 207, 255, 24))
            border.line((edge_x, y + 2, edge_x, y + tile_size - 3), fill=(226, 249, 255, 235), width=2)

    return frame.convert("RGB")


def render_frame(scenes: list[list[dict[str, object]]], layout: tuple[int, ...], time_seconds: float) -> Image.Image:
    scene_index = 0
    scene_start = 0.0
    for index, asset_count in enumerate(layout):
        scene_duration = SCENE_SECONDS[asset_count]
        if time_seconds < scene_start + scene_duration or index == len(layout) - 1:
            scene_index = index
            break
        scene_start += scene_duration

    asset_count = layout[scene_index]
    scene_duration = SCENE_SECONDS[asset_count]
    content_duration = scene_duration - SCENE_TRANSITION_SECONDS
    local_time = time_seconds - scene_start
    if local_time < content_duration:
        return render_scene(scenes[scene_index], scene_index, len(scenes), local_time)

    next_scene_index = (scene_index + 1) % len(scenes)
    transition = smoothstep((local_time - content_duration) / SCENE_TRANSITION_SECONDS)
    outgoing = render_scene(scenes[scene_index], scene_index, len(scenes), content_duration)
    incoming = render_scene(scenes[next_scene_index], next_scene_index, len(scenes), 0)
    return Image.blend(outgoing, incoming, transition)


def encode_video(scenes: list[list[dict[str, object]]], layout: tuple[int, ...], output: Path) -> float:
    duration = sum(SCENE_SECONDS[asset_count] for asset_count in layout)
    frame_count = round(duration * FPS)
    output.parent.mkdir(parents=True, exist_ok=True)
    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pixel_format",
        "rgb24",
        "-video_size",
        f"{CANVAS_SIZE[0]}x{CANVAS_SIZE[1]}",
        "-framerate",
        str(FPS),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "slow",
        "-crf",
        "19",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(output),
    ]
    process = subprocess.Popen(command, stdin=subprocess.PIPE)
    try:
        for frame_number in range(frame_count):
            frame = render_frame(scenes, layout, frame_number / FPS)
            process.stdin.write(frame.tobytes())
    finally:
        if process.stdin:
            process.stdin.close()
    if process.wait() != 0:
        raise RuntimeError("ffmpeg failed to encode the showcase video.")
    return duration


def write_manifest(
    assets: list[dict[str, str]],
    layout: tuple[int, ...],
    duration: float,
    path: Path,
    curated: bool,
) -> None:
    payload = {
        "source": f"{SITE_ORIGIN}/explore",
        "sort": "curated" if curated else "sharedAt",
        "capturedAt": datetime.now(timezone.utc).isoformat(),
        "sceneLayout": list(layout),
        "durationSeconds": duration,
        "assets": assets,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    if args.cover_only and not args.portfolio_cover:
        raise ValueError("--cover-only requires --portfolio-cover.")
    if args.portfolio_cover_hover and not args.portfolio_cover:
        raise ValueError("--portfolio-cover-hover requires --portfolio-cover.")

    if args.portfolio_cover:
        dragon = fetch_showcase_asset(PORTFOLIO_COVER_ID)
        renderer = Path(__file__).with_name("render-varco3d-cover.js")
        outputs = [args.portfolio_cover]
        if args.portfolio_cover_hover:
            outputs.append(args.portfolio_cover_hover)
        subprocess.run(
            ["node", renderer, dragon["overlayThumbnail"], dragon["thumbnail"], *outputs],
            check=True,
        )
        if args.cover_only:
            return

    layout = tuple(int(value.strip()) for value in args.layout.split(",") if value.strip())
    if not layout or any(asset_count not in SCENE_SECONDS for asset_count in layout):
        raise ValueError("--layout must contain only scene sizes 1 and 2.")

    asset_count = sum(layout)
    if args.asset_ids:
        if len(set(args.asset_ids)) != asset_count or len(args.asset_ids) != asset_count:
            raise ValueError(f"--asset-ids needs {asset_count} distinct IDs for the selected layout.")
        with ThreadPoolExecutor(max_workers=8) as executor:
            assets = list(executor.map(fetch_showcase_asset, args.asset_ids))
    else:
        assets = fetch_recent_assets(asset_count, args.request_limit)
    scenes = prepare_scenes(assets, layout)
    duration = encode_video(scenes, layout, args.output)
    first_scene_content_duration = SCENE_SECONDS[layout[0]] - SCENE_TRANSITION_SECONDS
    poster_frame = render_scene(scenes[0], 0, len(scenes), first_scene_content_duration)
    args.poster.parent.mkdir(parents=True, exist_ok=True)
    poster_frame.save(args.poster, "WEBP", quality=88, method=6)
    write_manifest(assets, layout, duration, args.manifest, curated=bool(args.asset_ids))

    print(f"Built {args.output} from {len(assets)} shared assets in scenes {layout}.")
    print(f"Poster: {args.poster}")
    print(f"Manifest: {args.manifest}")


if __name__ == "__main__":
    main()
