"""Image loading at the trust boundary: size caps BEFORE decode, then normalise to uint8 RGB."""

from __future__ import annotations

import struct

import cv2
import numpy as np

MAX_PIXELS = 50_000_000  # 50 MP: rejects decompression bombs before decoding
# Memory the decoder allocates: pixels x channels x bytes per sample. 300 MB admits a 16-bit RGB
# page scan up to the 50 MP cap (A4 at 600 dpi is 35 MP) and rejects 16-bit RGBA / gray+alpha
# bombs near 50 MP (400 MB). Peak while converting is ~2x this. The whole pipeline peaks higher on
# very large pages: working set ~1.1 GB on an A4 600 dpi page (35 MP), ~1.25 GB at 49 MP (measured
# 24 Dec); the 1 GB RSS gate is for the typical ~250-word page.
MAX_DECODED_BYTES = 300_000_000
# colour type -> channels as OpenCV's IMREAD_UNCHANGED returns them: gray+alpha and palette come
# back as 4 channels, and a tRNS chunk adds alpha to gray (0) and RGB (2)
_PNG_CHANNELS = {0: 1, 2: 3, 3: 4, 4: 4, 6: 4}
_PNG_SIG = b"\x89PNG\r\n\x1a\n"


def _png_size(b: bytes) -> tuple[int, int] | None:
    if b[:8] != _PNG_SIG or b[12:16] != b"IHDR" or len(b) < 26:
        return None
    w, h = struct.unpack(">II", b[16:24])
    return w, h


def _png_decoded_bytes(b: bytes) -> int | None:
    """Bytes OpenCV allocates for a PNG, from IHDR bit depth and colour type; None if invalid."""
    w, h = struct.unpack(">II", b[16:24])
    depth, ctype = b[24], b[25]
    if ctype not in _PNG_CHANNELS or depth not in (1, 2, 4, 8, 16):
        return None
    # a tRNS anywhere (even a false hit inside compressed data) only over-counts: the safe side
    channels = 4 if ctype in (0, 2) and b"tRNS" in b else _PNG_CHANNELS[ctype]
    return w * h * channels * (2 if depth == 16 else 1)


def _jpeg_size(b: bytes) -> tuple[int, int] | None:
    """Width/height from the first SOF marker; None if not a parseable JPEG."""
    if b[:2] != b"\xff\xd8":
        return None
    i = 2
    while i + 9 < len(b):
        if b[i] != 0xFF:
            i += 1
            continue
        marker = b[i + 1]
        if marker in (0xD8, 0x01) or 0xD0 <= marker <= 0xD7 or marker == 0xFF:
            i += 1 if marker == 0xFF else 2
            continue
        seg_len = struct.unpack(">H", b[i + 2 : i + 4])[0]
        if marker in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
            h, w = struct.unpack(">HH", b[i + 5 : i + 9])
            return w, h
        i += 2 + seg_len
    return None


def decode(data: bytes) -> np.ndarray:
    """Bytes -> HxWx3 uint8 RGB. Alpha is composited onto white (black for light ink on transparency,
    see _backdrop), so no text can hide in an alpha channel.

    Raises ValueError on unreadable, empty or oversized input.
    """
    if not data:
        raise ValueError("empty file")
    # Only formats whose size we can read from the header are accepted, so nothing is allocated
    # before the pixel cap is checked (OpenCV's own cap is 2^30 pixels and is fixed at import).
    if data[:8] == _PNG_SIG:
        size = _png_size(data)
        if size is not None:
            need = _png_decoded_bytes(data)
            if need is None:
                raise ValueError("malformed PNG header")
            if need > MAX_DECODED_BYTES:
                raise ValueError(
                    f"PNG would decode to {need // 1_000_000} MB (pixels x channels x bytes per "
                    f"sample); limit is {MAX_DECODED_BYTES // 1_000_000} MB. Save it as 8-bit, "
                    "without alpha, or at a lower resolution."
                )
    elif data[:2] == b"\xff\xd8":
        size = _jpeg_size(data)
    else:
        raise ValueError("unsupported format: only PNG and JPEG are accepted")
    if size is None or 0 in size:
        raise ValueError("malformed PNG/JPEG header")
    if size[0] * size[1] > MAX_PIXELS:
        raise ValueError(f"image is {size[0]}x{size[1]}; limit is {MAX_PIXELS // 1_000_000} MP")
    buf = np.frombuffer(data, np.uint8)
    # JPEG: IMREAD_COLOR applies EXIF orientation. Others: UNCHANGED keeps alpha and 16-bit depth.
    flag = cv2.IMREAD_COLOR if data[:2] == b"\xff\xd8" else cv2.IMREAD_UNCHANGED
    try:
        img = cv2.imdecode(buf, flag)
    except cv2.error as e:  # e.g. a header over OpenCV's pixel cap
        raise ValueError("not a decodable image (decoder refused it)") from e
    if img is None or img.size == 0:
        raise ValueError("not a decodable image")
    if img.dtype == np.uint16:
        img >>= 8  # in place: one 8-bit copy, not a second 16-bit one
        img = img.astype(np.uint8)
    elif img.dtype != np.uint8:
        img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    if img.shape[2] == 4:
        img = _flatten(img, _backdrop(img))
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def _backdrop(img: np.ndarray, samples: int = 1_000_000) -> int:
    """Grey level to composite onto: 255 (white), unless the text-sized ink is mostly light, as
    with white text on a transparent background: then 0 (black), or the text would vanish into the
    white. Only glyph-sized blobs of visible pixels (each at most 1% of the image) decide, weighted
    by alpha, so faded ink counts and an opaque card or banner does not outvote a caption beside
    it (audit 12); with no such blob, all visible pixels do. Judged on a strided sample of about
    `samples` pixels: no full-size copy."""
    step = max(1, int((img.shape[0] * img.shape[1] / samples) ** 0.5))
    s = img[::step, ::step]
    a = s[..., -1]
    n, label, stats, _ = cv2.connectedComponentsWithStats((a > 0).astype(np.uint8), connectivity=8)
    small = np.r_[False, stats[1:, cv2.CC_STAT_AREA] <= 0.01 * a.size]
    ink = small[label] if small.any() else a > 0
    if not ink.any():
        return 255
    light = np.average(s[..., :-1][ink].mean(axis=1), weights=a[ink].astype(np.float64))
    return 0 if light > 127 else 255


def _flatten(img: np.ndarray, bg: int = 255, rows: int = 512) -> np.ndarray:
    """Composite colour channels (all but the last) over a grey level `bg` (255 = white) using the
    last channel as alpha.

    Integer maths in row blocks: c*a + bg*(255-a) + 127 <= 65152 fits uint16, and memory stays
    near the size of the input instead of several float32 copies of it.
    """
    out = np.empty(img.shape[:2] + (img.shape[2] - 1,), np.uint8)
    for r in range(0, img.shape[0], rows):
        blk = img[r : r + rows]
        a = blk[..., -1:].astype(np.uint16)
        out[r : r + rows] = (blk[..., :-1] * a + bg * (255 - a) + 127) // 255
    return out


def encode_png(rgb: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    if not ok:
        raise ValueError("PNG encoding failed")
    return buf.tobytes()
