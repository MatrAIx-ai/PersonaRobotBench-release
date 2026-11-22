#!/usr/bin/env python3
"""Serve a verified, explicit gallery snapshot over loopback only.

The manifest belongs outside the public directory. Only its named HTML/MP4/PNG
files are reachable; the server never translates an HTTP path to a disk path.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import re
import socket
from socketserver import ThreadingMixIn
import stat
import struct
import threading
import zlib


FORMAT = "persona_robot_bench.public_gallery.v1"
LEGACY_PREFIX = "/proxy/8765/"
MIME_TYPES = {".html": "text/html; charset=utf-8", ".mp4": "video/mp4", ".png": "image/png"}
CSP = ("default-src 'none'; style-src 'unsafe-inline'; media-src 'self'; img-src 'self'; "
       "base-uri 'none'; frame-ancestors 'none'; form-action 'none'")
CHUNK_SIZE = 64 * 1024
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def verify_png_fd(fd: int, size: int) -> None:
    """Validate static PNG structure on the verified descriptor, without imports
    or full-image allocations. Pixel decoding/visual review remains separate.
    Reject truncated/CRC-invalid chunks, invalid IHDR, animation, and payloads
    appended after IEND; a suffix or eight-byte magic alone is insufficient.
    """
    if os.pread(fd, 8, 0) != PNG_SIGNATURE:
        raise ValueError("Source is not a PNG with a valid signature")
    offset, seen, idat_closed = 8, set(), False
    color_type = bit_depth = None
    idat_bytes = 0
    while offset < size:
        header = os.pread(fd, 8, offset)
        if len(header) != 8:
            raise ValueError("Truncated PNG chunk")
        length, kind = struct.unpack(">I4s", header)
        if (length > 0x7fffffff or offset + length + 12 > size
                or re.fullmatch(rb"[A-Za-z]{4}", kind) is None
                or kind[2:3].islower()):
            raise ValueError("Invalid PNG chunk length or type")
        if not seen and kind != b"IHDR":
            raise ValueError("PNG must start with IHDR")
        if kind in {b"acTL", b"fcTL", b"fdAT"}:
            raise ValueError("Only static PNG images are allowed")
        if kind[:1].isupper() and kind not in {b"IHDR", b"PLTE", b"IDAT", b"IEND"}:
            raise ValueError("Unsupported critical PNG chunk")
        if kind == b"IHDR":
            if seen or length != 13:
                raise ValueError("Invalid PNG IHDR")
            width, height, bit_depth, color_type, compression, filtering, interlace = struct.unpack(
                ">IIBBBBB", os.pread(fd, 13, offset + 8))
            depths = {0: {1, 2, 4, 8, 16}, 2: {8, 16}, 3: {1, 2, 4, 8}, 4: {8, 16}, 6: {8, 16}}
            if (not 0 < width <= 0x7fffffff or not 0 < height <= 0x7fffffff
                    or bit_depth not in depths.get(color_type, set())
                    or compression != 0 or filtering != 0 or interlace not in (0, 1)):
                raise ValueError("Invalid PNG image header")
        elif kind == b"PLTE":
            if (b"PLTE" in seen or b"IDAT" in seen or color_type in (0, 4)
                    or not 0 < length <= 768 or length % 3
                    or (color_type == 3 and length // 3 > 2 ** bit_depth)):
                raise ValueError("Invalid PNG palette")
        elif kind == b"IDAT":
            if idat_closed or (color_type == 3 and b"PLTE" not in seen):
                raise ValueError("Invalid PNG image-data ordering")
            idat_bytes += length
        elif b"IDAT" in seen:
            idat_closed = True
        crc, cursor, remaining = zlib.crc32(kind), offset + 8, length
        while remaining:
            block = os.pread(fd, min(CHUNK_SIZE, remaining), cursor)
            if not block:
                raise ValueError("Truncated PNG payload")
            crc = zlib.crc32(block, crc)
            cursor += len(block)
            remaining -= len(block)
        if os.pread(fd, 4, cursor) != struct.pack(">I", crc & 0xffffffff):
            raise ValueError("PNG chunk checksum mismatch")
        offset += length + 12
        seen.add(kind)
        if kind == b"IEND":
            if length or not idat_bytes or offset != size:
                raise ValueError("Invalid PNG ending or trailing content")
            return
    raise ValueError("PNG is missing IEND")


def canonical_url(value: object) -> bool:
    """Require one literal ASCII spelling; reject all percent encoding."""
    return (isinstance(value, str)
            and re.fullmatch(r"/[A-Za-z0-9._/-]+", value) is not None
            and all(part not in ("", ".", "..") for part in value[1:].split("/")))


def open_without_symlinks(path: Path) -> int:
    """Open each component relative to its predecessor, never following links."""
    path = Path(os.path.abspath(path))
    directory = os.open("/", os.O_RDONLY | os.O_DIRECTORY)
    try:
        for component in path.parts[1:-1]:
            child = os.open(component, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                            dir_fd=directory)
            os.close(directory)
            directory = child
        return os.open(path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK,
                       dir_fd=directory)
    finally:
        os.close(directory)


@dataclass(frozen=True)
class Asset:
    fd: int
    size: int
    sha256: str
    content_type: str


class Snapshot:
    def __init__(self, root: Path, manifest: Path):
        self.assets: dict[str, Asset] = {}
        root = Path(os.path.abspath(root))
        manifest = Path(os.path.abspath(manifest))
        if manifest == root or root in manifest.parents:
            raise ValueError("The manifest must be outside the public root")
        try:
            manifest_fd = open_without_symlinks(manifest)
            with os.fdopen(manifest_fd, "r", encoding="utf-8") as stream:
                if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                    raise ValueError("Manifest must be a regular file")
                document = json.load(stream)
            if (not isinstance(document, dict) or document.get("format") != FORMAT
                    or not isinstance(document.get("files"), list)):
                raise ValueError("Unsupported manifest format")
            for row in document["files"]:
                self._add(root, row)
            if "/pilot_preview.html" not in self.assets:
                raise ValueError("Manifest must include /pilot_preview.html")
        except BaseException:
            self.close()
            raise

    def _add(self, root: Path, row: object) -> None:
        if not isinstance(row, dict):
            raise ValueError("Invalid manifest entry")
        url, relative = row.get("url"), row.get("path")
        if (not canonical_url(url) or not isinstance(relative, str)
                or relative.startswith("/") or not canonical_url("/" + relative)):
            raise ValueError("Manifest paths must be canonical relative paths")
        if url.startswith(LEGACY_PREFIX) or url in self.assets:
            raise ValueError("Duplicate or reserved manifest URL")
        suffix = Path(relative).suffix
        if suffix not in MIME_TYPES or Path(url).suffix != suffix:
            raise ValueError("Only matching HTML, MP4 and PNG MIME types are allowed")
        expected_hash, expected_size = row.get("sha256"), row.get("bytes")
        if (not isinstance(expected_hash, str)
                or re.fullmatch(r"[0-9a-f]{64}", expected_hash) is None
                or type(expected_size) is not int or expected_size < 0):
            raise ValueError("Invalid manifest hash or size")
        fd = open_without_symlinks(root / relative)
        try:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or info.st_size != expected_size:
                raise ValueError("Snapshot file type or size differs from manifest")
            if suffix == ".png":
                verify_png_fd(fd, expected_size)
            elif os.pread(fd, 8, 0) == PNG_SIGNATURE:
                raise ValueError("PNG content requires a matching .png suffix")
            digest = hashlib.sha256()
            offset = 0
            while chunk := os.pread(fd, CHUNK_SIZE, offset):
                digest.update(chunk)
                offset += len(chunk)
            if offset != expected_size or digest.hexdigest() != expected_hash:
                raise ValueError("Snapshot checksum differs from manifest")
            self.assets[url] = Asset(fd, expected_size, expected_hash, MIME_TYPES[suffix])
        except BaseException:
            os.close(fd)
            raise

    def close(self) -> None:
        for asset in self.assets.values():
            os.close(asset.fd)
        self.assets.clear()


def requested_asset(target: str) -> str | None:
    if len(target) > 8192 or "#" in target:
        return None
    path = target.partition("?")[0]
    if path in ("/", LEGACY_PREFIX):
        return "/pilot_preview.html"
    if not canonical_url(path):
        return None
    if path.startswith(LEGACY_PREFIX):
        path = "/" + path[len(LEGACY_PREFIX):]
    return path


def byte_range(value: str, size: int) -> tuple[int, int]:
    """Parse exactly one satisfiable bytes range (inclusive endpoints)."""
    match = re.fullmatch(r"bytes=([0-9]*)-([0-9]*)", value.strip())
    if not match or not any(match.groups()) or not size:
        raise ValueError("Invalid or unsatisfiable range")
    first, last = match.groups()
    if len(first) > 20 or len(last) > 20:
        raise ValueError("Range is too large")
    if not first:
        length = int(last)
        if length == 0:
            raise ValueError("Empty suffix range")
        return max(0, size - length), size - 1
    start, end = int(first), int(last) if last else size - 1
    if start >= size or end < start:
        raise ValueError("Unsatisfiable range")
    return start, min(end, size - 1)


class GalleryHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "PersonaRobotBench"
    sys_version = ""

    def version_string(self) -> str:
        return self.server_version

    def end_headers(self) -> None:
        self.send_header("Content-Security-Policy", CSP)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Robots-Tag", "noindex, nofollow, noarchive")
        # Keep the hash-bound snapshot unchanged through the public proxy,
        # including disabling automatically injected analytics beacons.
        self.send_header("Cache-Control", "no-store, no-transform")
        self.send_header("Connection", "close")
        self.close_connection = True
        super().end_headers()

    def parse_request(self) -> bool:
        if not super().parse_request():
            return False
        # BaseHTTPRequestHandler normalizes a leading //; inspect its raw target.
        words = self.requestline.split()
        target = words[1] if len(words) >= 2 else ""
        if requested_asset(target) is None:
            self.send_error(404)
            return False
        self.path = target
        if self.command not in ("GET", "HEAD"):
            self.send_response(405)
            self.send_header("Allow", "GET, HEAD")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return False
        return True

    def handle_expect_100(self) -> bool:
        self.send_error(417)
        return False

    def send_error(self, code: int, message=None, explain=None) -> None:
        # Never reflect request paths or filesystem errors in a response body.
        self.send_response(code)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_HEAD(self) -> None:
        self._serve(body=False)

    def do_GET(self) -> None:
        self._serve(body=True)

    def _serve(self, body: bool) -> None:
        asset = self.server.snapshot.assets.get(requested_asset(self.path))
        if asset is None:
            self.send_error(404)
            return
        start, end, status = 0, asset.size - 1, 200
        range_headers = self.headers.get_all("Range", [])
        if range_headers:
            try:
                if len(range_headers) != 1:
                    raise ValueError("Multiple range headers")
                start, end = byte_range(range_headers[0], asset.size)
                status = 206
            except ValueError:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{asset.size}")
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
        self.send_response(status)
        self.send_header("Content-Type", asset.content_type)
        self.send_header("Content-Length", str(max(0, end - start + 1)))
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("ETag", f'"{asset.sha256}"')
        if status == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{asset.size}")
        self.end_headers()
        if body:
            try:
                while start <= end:
                    chunk = os.pread(asset.fd, min(CHUNK_SIZE, end - start + 1), start)
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    start += len(chunk)
            except (BrokenPipeError, ConnectionResetError, socket.timeout):
                pass

    def log_message(self, format: str, *args) -> None:
        # Paths/queries may contain user-supplied secrets; omit request logging.
        pass


class GalleryServer(ThreadingMixIn, HTTPServer):
    daemon_threads = True
    block_on_close = False
    request_queue_size = 16

    def __init__(self, snapshot: Snapshot, port: int = 8766,
                 listen_fd: int | None = None):
        self.snapshot = snapshot
        self.slots = threading.BoundedSemaphore(16)
        if listen_fd is None:
            super().__init__(("127.0.0.1", port), GalleryHandler)
            return
        # A supervisor can retain its own descriptor for this listener across
        # child restarts. The child owns only the descriptor passed to it.
        super().__init__(("127.0.0.1", port), GalleryHandler, bind_and_activate=False)
        try:
            listener = socket.socket(fileno=listen_fd)
            try:
                if (listener.getsockopt(socket.SOL_SOCKET, socket.SO_TYPE) != socket.SOCK_STREAM
                        or listener.getsockopt(socket.SOL_SOCKET, socket.SO_ACCEPTCONN) != 1
                        or listener.getsockname() != ("127.0.0.1", port)):
                    raise ValueError("Inherited socket must listen on the requested IPv4 loopback port")
                listener.setblocking(True)
            except BaseException:
                listener.close()
                raise
            self.socket.close()
            self.socket = listener
            self.server_address = listener.getsockname()
            self.server_name = socket.getfqdn(self.server_address[0])
            self.server_port = self.server_address[1]
        except BaseException:
            self.server_close()
            raise

    def get_request(self):
        connection, address = super().get_request()
        connection.settimeout(15)
        return connection, address

    def process_request(self, request, client_address) -> None:
        if not self.slots.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self.slots.release()
            raise

    def process_request_thread(self, request, client_address) -> None:
        try:
            super().process_request_thread(request, client_address)
        finally:
            self.slots.release()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--port", type=int, choices=(8765, 8766), default=8766)
    parser.add_argument("--listen-fd", type=int,
                        help="Adopt an inherited, already listening IPv4 loopback socket")
    args = parser.parse_args()
    snapshot = Snapshot(args.root, args.manifest)
    try:
        with GalleryServer(snapshot, args.port, listen_fd=args.listen_fd) as server:
            print(f"Serving {len(snapshot.assets)} verified files on "
                  f"http://127.0.0.1:{args.port}", flush=True)
            try:
                server.serve_forever(poll_interval=0.5)
            except KeyboardInterrupt:
                pass
    finally:
        snapshot.close()


if __name__ == "__main__":
    main()
