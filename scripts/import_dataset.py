"""Download the public basketball release, including actual Git LFS contents.

Uses Python's standard library. Keeps upstream paths and records checksums.
"""
import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import urllib.request
from datetime import datetime, timezone

REPO = "SkillCorner/opendata-basketball"
ROOT = Path(__file__).resolve().parents[1] / "data/raw/skillcorner"


def request(url):
    return urllib.request.urlopen(
        urllib.request.Request(url, headers={"User-Agent": "basketball-research-import"}),
        timeout=120,
    )


def get_json(url):
    with request(url) as response:
        return json.load(response)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def download(url, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".part")
    with request(url) as response, temporary.open("wb") as stream:
        for block in iter(lambda: response.read(1024 * 1024), b""):
            stream.write(block)
    return temporary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--commit", help="Import a specific upstream Git commit instead of main")
    args = parser.parse_args()
    if args.commit and (len(args.commit) != 40 or any(char not in "0123456789abcdef" for char in args.commit)):
        parser.error("--commit must be a full lowercase Git SHA")
    ROOT.mkdir(parents=True, exist_ok=True)
    commit = args.commit or get_json(f"https://api.github.com/repos/{REPO}/commits/main")["sha"]
    tree = get_json(f"https://api.github.com/repos/{REPO}/git/trees/{commit}?recursive=1")
    if tree.get("truncated"):
        raise RuntimeError("Incomplete repository tree")
    entries = [entry for entry in tree["tree"] if entry["type"] == "blob"
               and (entry["path"].startswith(("data/", "docs/"))
                    or entry["path"] in ("README.md", "LICENSE", ".gitattributes"))]
    print(f"Source commit: {commit}. Importing {len(entries)} files.", flush=True)

    def fetch(entry):
        relative = entry["path"]
        if relative.startswith("/") or ".." in Path(relative).parts:
            raise ValueError("Unexpected source path")
        destination = ROOT / relative
        raw_url = f"https://raw.githubusercontent.com/{REPO}/{commit}/{relative}"
        with request(raw_url) as response:
            contents = response.read()
        # Verify the Git blob before interpreting it as data or an LFS pointer.
        blob_hash = hashlib.sha1(f"blob {len(contents)}\0".encode() + contents).hexdigest()
        if blob_hash != entry["sha"]:
            raise RuntimeError(f"Git blob checksum mismatch: {relative}")
        expected = None
        if contents.startswith(b"version https://git-lfs.github.com/spec/v1\n"):
            fields = dict(line.split(" ", 1) for line in contents.decode().splitlines())
            expected = fields["oid"].removeprefix("sha256:")
            expected_size = int(fields["size"])
            if destination.exists() and destination.stat().st_size == expected_size and sha256(destination) == expected:
                print(f"Already verified: {relative}", flush=True)
            else:
                temporary = download(f"https://media.githubusercontent.com/media/{REPO}/{commit}/{relative}", destination)
                if temporary.stat().st_size != expected_size or sha256(temporary) != expected:
                    raise RuntimeError(f"LFS checksum/size mismatch: {relative}")
                os.replace(temporary, destination)
                print(f"Downloaded: {relative} ({expected_size / 1e6:.1f} MB)", flush=True)
        else:
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = destination.with_name(destination.name + ".part")
            temporary.write_bytes(contents)
            os.replace(temporary, destination)
        return {"path": relative, "bytes": destination.stat().st_size,
                "sha256": expected or sha256(destination), "git_blob_sha": entry["sha"]}

    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        files = list(pool.map(fetch, entries))
    manifest = {"repository": f"https://github.com/{REPO}", "commit": commit,
                "imported_at_utc": datetime.now(timezone.utc).isoformat(),
                "files": sorted(files, key=lambda item: item["path"])}
    (ROOT / "IMPORT_MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Complete: {len(files)} verified files, {sum(f['bytes'] for f in files)/1e6:.1f} MB.", flush=True)


if __name__ == "__main__":
    main()
