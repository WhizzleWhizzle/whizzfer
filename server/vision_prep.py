"""Image input for the vision encoder: decode, resize to whole 32-pixel cells (transformers' Qwen2-VL / Qwen3-VL
smart_resize and bicubic PIL resize), and turn an OpenAI image part into pixels.

Each 32 x 32 pixel cell becomes one image token. The token budget bounds the pixel count: max_tokens * 1024 pixels at
most, min_tokens * 1024 at least (llama.cpp's defaults for this model: 8 and 4096 tokens).
"""
import base64, binascii, hashlib, io, math

CELL = 32                  # patch 16 x spatial merge 2
MAX_DATA_BYTES = 32 << 20  # encoded image size limit
MAX_SOURCE_PIXELS = 100_000_000


class ImageError(ValueError):
    pass


def smart_resize(height, width, factor=CELL, min_pixels=8 * 1024, max_pixels=4096 * 1024):
    """transformers' smart_resize: sides rounded to multiples of factor, the area kept within [min, max] pixels"""
    if min(height, width) <= 0:
        raise ImageError("image has no pixels")
    if max(height, width) / min(height, width) > 200:
        raise ImageError(f"image aspect ratio {max(height, width) / min(height, width):.0f}:1 is above 200:1")
    h_bar = round(height / factor) * factor
    w_bar = round(width / factor) * factor
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return max(factor, h_bar), max(factor, w_bar)


def load_image(data, max_tokens=1024, min_tokens=8):
    """encoded image bytes -> (rgb bytes H x W x 3, (rows, cols) of image tokens)"""
    try:
        from PIL import Image, ImageOps
    except ImportError as e:
        raise ImageError("images need Pillow: run setup.bat (or pip install pillow in .venv)") from e
    if len(data) > MAX_DATA_BYTES:
        raise ImageError(f"image is {len(data) >> 20} MiB; the limit is {MAX_DATA_BYTES >> 20} MiB")
    Image.MAX_IMAGE_PIXELS = MAX_SOURCE_PIXELS
    try:
        im = Image.open(io.BytesIO(data))
        im = ImageOps.exif_transpose(im)
        if im.mode in ("RGBA", "LA", "P") or "transparency" in im.info:
            im = im.convert("RGBA")
            bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
            im = Image.alpha_composite(bg, im)
        im = im.convert("RGB")
    except ImageError:
        raise
    except Exception as e:  # PIL raises many types for bad input
        raise ImageError(f"cannot decode the image: {e}") from e
    w, h = im.size
    h2, w2 = smart_resize(h, w, CELL, max(1, min_tokens) * CELL * CELL, max(1, max_tokens) * CELL * CELL)
    if (w2, h2) != (w, h):
        im = im.resize((w2, h2), resample=Image.BICUBIC)
    return im.tobytes(), (h2 // CELL, w2 // CELL)


def part_bytes(part):
    """the encoded image of an OpenAI content part ({"type": "image_url", "image_url": {"url": "data:..."}} or
    {"type": "image", ...}); only data URLs (base64) are accepted"""
    url = None
    iu = part.get("image_url")
    if isinstance(iu, dict):
        url = iu.get("url")
    elif isinstance(iu, str):
        url = iu
    if url is None:
        url = part.get("image") or part.get("url")
    if isinstance(url, dict):
        url = url.get("url")
    if not isinstance(url, str) or not url:
        raise ImageError("image part without a URL")
    if url.startswith(("http://", "https://")):
        raise ImageError("image URLs are not fetched; send the image as a data URL (data:image/png;base64,...)")
    if url.startswith("data:"):
        head, _, payload = url.partition(",")
        if ";base64" not in head:
            raise ImageError("only base64 data URLs are supported")
    else:
        payload = url  # bare base64
    try:
        return base64.b64decode(payload, validate=False)
    except (binascii.Error, ValueError) as e:
        raise ImageError(f"bad base64 image data: {e}") from e


def digest(rgb, rows, cols):
    """identity of an image as the encoder sees it (pixels and grid): prompts reuse cached state only across equal ones"""
    return hashlib.sha256(rgb + f"|{rows}x{cols}".encode()).hexdigest()[:24]
