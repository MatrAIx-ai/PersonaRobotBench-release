#!/usr/bin/env python3
"""Acquire only the manifest-selected ARCTIC release members via HTTP ranges.

Credentials stay in an owner-only local JSON file; no cookies or secrets are
saved in provenance. Raw source files are immutable and extracted ZIP members
are checked by zipfile's CRC and then hashed. Uses normal official portal login.
"""
from __future__ import annotations

import argparse
import hashlib
import http.cookiejar
import io
import json
from pathlib import Path
import re
import urllib.parse
import urllib.request
import zipfile


class RangeZip(io.RawIOBase):
    def __init__(self, opener, url, post_data):
        self.opener, self.url, self.post_data = opener, url, post_data
        self.pos = 0
        self.bytes_received = 0
        self.requests = 0
        self.size = None
        # The official PHP endpoint treats an end offset of zero as omitted.
        # Request two bytes, not 0-0, to avoid an unbounded server response.
        self._request(0, 1)

    def _request(self, start, end):
        req = urllib.request.Request(self.url, data=self.post_data,
                                     headers={"Range": f"bytes={start}-{end}"})
        with self.opener.open(req, timeout=90) as response:
            content_range = response.headers.get("Content-Range", "")
            match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", content_range)
            if response.status != 206 or not match:
                raise RuntimeError("Official server did not authorize a bounded range response")
            actual_start, actual_end, size = map(int, match.groups())
            if (actual_start, actual_end) != (start, end):
                raise RuntimeError("Unexpected HTTP Content-Range")
            self.size = size
            result = response.read()
        if len(result) != end - start + 1:
            raise RuntimeError("Incomplete range response")
        self.bytes_received += len(result)
        self.requests += 1
        return result

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = offset if whence == 0 else (self.pos if whence == 1 else self.size) + offset
        if self.pos < 0:
            raise ValueError("Negative seek")
        return self.pos

    def read(self, n=-1):
        end = self.size if n < 0 else min(self.size, self.pos + n)
        if end <= self.pos:
            return b""
        result = self._request(self.pos, end - 1)
        self.pos = end
        return result


def official_session(credentials_path):
    if credentials_path.stat().st_mode & 0o077:
        raise PermissionError("Credentials file must be owner-only")
    credentials = json.loads(credentials_path.read_text())["arctic.is.tue.mpg.de"]
    post = urllib.parse.urlencode({"username": credentials["username"],
                                  "password": credentials["password"]}).encode()
    opener = urllib.request.build_opener(
        urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar()))
    opener.open("https://arctic.is.tue.mpg.de/login.php", timeout=40).read()
    opener.open("https://arctic.is.tue.mpg.de/login.php", post, timeout=40).read()
    return opener, post


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def extract_member(archive, member, destination, archive_url):
    info = archive.getinfo(member)
    payload = archive.read(info)  # Verifies ZIP CRC before writing.
    digest = hashlib.sha256(payload).hexdigest()
    if destination.exists():
        if sha256(destination) != digest:
            raise FileExistsError(f"Refusing to overwrite changed raw source: {destination}")
    else:
        destination.parent.mkdir(parents=True, exist_ok=True)
        tmp = destination.with_suffix(destination.suffix + ".partial")
        tmp.write_bytes(payload)
        tmp.replace(destination)
    return {"archive_url": archive_url, "archive_member": member,
            "local_path": str(destination), "bytes": len(payload),
            "sha256": digest, "zip_crc32": f"{info.CRC:08x}",
            "compressed_bytes": info.compress_size,
            "acquisition": "authenticated HTTP 206 ranges; ZIP CRC verified"}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument("--list", action="store_true", help="List archive members without downloading payloads")
    args = p.parse_args()
    root = args.root.resolve()
    opener, post = official_session(root / ".tools/credentials/dataset_accounts.json")
    urls = (root / "data/raw/arctic/misc.txt").read_text().splitlines()
    urls = [u for u in urls if u.endswith(("raw_seqs.zip", "meta.zip"))]
    records = []
    transfers = []
    manifest = json.loads((root / "manifests/arctic.json").read_text())
    ids = [s["sample_id"] for s in manifest["samples"] if s["user_id"] in {"s01", "s02"}]
    objects = {name.split("/")[1].split("_")[0] for name in ids}
    subjects = {name.split("/")[0] for name in ids}
    destination_root = root / "data/raw/arctic_authorized"
    for url in urls:
        remote = RangeZip(opener, url, post)
        archive = zipfile.ZipFile(remote)
        names = archive.namelist()
        if args.list:
            print(json.dumps({"archive": url.rsplit("/", 1)[-1], "archive_bytes": remote.size,
                              "members": names if url.endswith("meta.zip") else names[:25]}, indent=2))
            continue
        if url.endswith("raw_seqs.zip"):
            selected = [n for n in names if any(n.endswith("/" + sid + suffix)
                        for sid in ids for suffix in (".mano.npy", ".object.npy", ".smplx.npy", ".egocam.dist.npy"))]
            if len(selected) != len(ids) * 4:
                raise RuntimeError(f"Expected four parameter files per selected sequence, got {len(selected)}")
        else:
            selected = [n for n in names if not n.endswith("/") and (
                n.endswith(("/misc.json", "/object_meta.json"))
                or (any(f"/object_vtemplates/{obj}/" in n for obj in objects)
                    and Path(n).name in {"bottom.obj", "top.obj", "mesh.obj", "parts.json", "object_params.json"})
                or any(f"/subject_vtemplates/{subject}" in n for subject in subjects))]
        for member in selected:
            parts = Path(member).parts
            anchor = "raw_seqs" if url.endswith("raw_seqs.zip") else "meta"
            rel = Path(*parts[parts.index(anchor):])
            destination = destination_root / rel
            rec = extract_member(archive, member, destination, url)
            rec["local_path"] = str(destination.relative_to(root))
            records.append(rec)
            print(json.dumps({"member": member, "bytes": rec["bytes"], "sha256": rec["sha256"]}), flush=True)
        transfers.append({"archive_url": url, "archive_bytes": remote.size,
                          "received_bytes": remote.bytes_received, "range_requests": remote.requests,
                          "selected_members": len(selected), "full_archive_downloaded": False})
    if not args.list:
        result = {"status": "PASS_SOURCE_ACQUISITION", "source_ids": ids,
                  "files": records, "transfers": transfers,
                  "auth": "User-provided authorized account through normal official login; secrets excluded",
                  "license_url": "https://arctic.is.tue.mpg.de/license.html"}
        destination_root.mkdir(parents=True, exist_ok=True)
        (destination_root / "acquisition.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps({"status": result["status"], "files": len(records), "transfers": transfers}, indent=2))


if __name__ == "__main__":
    main()
