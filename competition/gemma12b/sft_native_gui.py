"""Prepare AiTZ train-only grounding targets from verified taps and pre-action CoAT annotations."""

import argparse
import hashlib
import io
import json
import re
import shutil
import zipfile
from collections import Counter, defaultdict
from itertools import zip_longest
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import numpy as np
from fetch import SOURCES, directory
from panel import OUT, normalized, rank, read_lines
from PIL import Image
from scipy.fft import dctn
from sft_app_rows import Reservations, pixels, sha

REPO = "leosltl/Android-in-the-Zoo-mirror"
REVISION = "fc980b44955942da3a1fa69f659e1ae1a4c35d46"
FILENAME = "android_in_the_zoo.zip"
CHECKSUM = "2a0cff67827b558ba7e2c810d4e06fe1a6c6474564a1b71eee3f215033fb5a44"
DEST = OUT / "sft-native-parts"
ROOT = "android_in_the_zoo/train/"
ICONS = {
    "ICON_SEARCH": ("search", "magnifying glass"),
    "ICON_MAGNIFYING_GLASS": ("search", "magnifying glass"),
    "ICON_SETTINGS": ("settings", "gear"),
    "ICON_MENU": ("menu", "hamburger"),
    "ICON_CLOSE": ("close", "cross", "x icon"),
    "ICON_PLUS": ("plus", "add"),
    "ICON_REFRESH": ("refresh", "reload"),
    "ICON_SHARE": ("share",),
    "ICON_DELETE": ("delete", "trash"),
    "ICON_ENVELOPE": ("envelope", "mail icon"),
    "ICON_ARROW_BACKWARD": ("back arrow", "back button"),
    "ICON_MICROPHONE": ("microphone",),
    "ICON_HOME": ("home",),
    "ICON_CAMERA": ("camera",),
}
UNSAFE = re.compile(
    r"\b(?:exploit|vulnerabilit\w*|hack(?:ing)?|malware|spyware|bypass|steal|gun|rifle|weapon|bomb|suicide|porn)\b",
    re.I,
)
LEAK = re.compile(r"<\||\|>|(?:\d{1,4}(?:\.\d+)?\s*[,;]\s*\d{1,4}(?:\.\d+)?)|\b(?:bounding box|coordinates?)\b", re.I)
VISUAL = re.compile(
    r"\b(?:visible|displayed|shown|screen|icon|button|option|field|menu|tab|bar|top|bottom|left|right|center|middle|located|label|list|next to)\b",
    re.I,
)


def archive():
    path = directory("aitz") / FILENAME
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        with NamedTemporaryFile(dir=path.parent, delete=False) as temp:
            partial = Path(temp.name)
            try:
                with urlopen(
                    f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/{FILENAME}", timeout=120
                ) as src:
                    shutil.copyfileobj(src, temp, 4 << 20)
                temp.flush()
                if sha(partial) != CHECKSUM:
                    raise ValueError("AiTZ archive checksum mismatch.")
                partial.replace(path)
            finally:
                partial.unlink(missing_ok=True)
    if sha(path) != CHECKSUM:
        raise ValueError("AiTZ archive checksum mismatch.")
    return path


def phrases(text, aliases):
    terms = " " + normalized(text) + " "
    return any(" " + normalized(a) + " " in terms for a in aliases)


def target(kind, value):
    label = " ".join(value.split())
    if kind == "TEXT" and re.fullmatch(r"[A-Za-z][\w .’'&+:/-]{1,55}", label, re.ASCII):
        return ("text", label, [label])
    if kind in ICONS:
        aliases = ICONS[kind]
        return ("icon", aliases[0], aliases)
    return None


def concept(row, size):
    if row["result_action_type"] != 4:
        return None
    touch, lift = (json.loads(row[k]) for k in ("result_touch_yx", "result_lift_yx"))
    if max(abs(a - b) for a, b in zip(touch, lift, strict=True)) > 0.01:
        return None
    if not all(0 <= p <= 1 for p in touch + lift):
        return None
    action = row.get("coat_action_desc") or ""
    reason = row.get("coat_action_think") or ""
    if not re.match(r"^\s*(click|tap|press|select|touch)\b", action, re.I):
        return None
    if UNSAFE.search(" ".join([action, reason, row["instruction"]])) or LEAK.search(action + " " + reason):
        return None
    # A label mentioned only as the destination of the action is not the element being tapped.
    direct = re.split(
        r"\b(?:to (?:open|find|search|see|enter|access|go|view|navigate|display|install)|located|next to|below the|above the|from the|at the|in the (?:upper|lower|top|bottom|middle|center|list))\b|[,;]",
        action,
        maxsplit=1,
        flags=re.I,
    )[0]
    width, height = size
    arrays = [json.loads(row[k]) for k in ("ui_types", "ui_text", "ui_positions")]
    elems = [(target(k, text), box) for k, text, box in zip(*arrays, strict=True)]
    names = Counter((t[0], normalized(t[1])) for t, _ in elems if t)
    matches = []
    for t, box in elems:
        if not t or names[t[0], normalized(t[1])] != 1 or not phrases(direct, t[2]):
            continue
        if t[0] == "icon" and not re.search(
            r"\b(?:icon|symbol|arrow|magnifying glass|hamburger|gear)\b", direct, re.I
        ):
            continue
        if t[0] == "text" and re.search(r"\b(?:icon|symbol)\b", direct, re.I) and not re.search(r'["“]', direct):
            continue
        y, x, h, w = box  # Original AITW UI annotations use top, left, height, width in pixels.
        if w < 3 or h < 3 or not (0 <= x < x + w <= width and 0 <= y < y + h <= height):
            continue
        if not all(x <= px * width <= x + w and y <= py * height <= y + h for py, px in (touch, lift)):
            continue
        sentences = re.split(r"(?<=[.!?])\s+", reason.strip())
        evidence = next(
            (
                s
                for s in sentences
                if phrases(s, t[2])
                and VISUAL.search(s)
                and not re.search(
                    r"\b(?:either|whether|or|might|unclear|then)\b|does(?: not|n.t) (?:show|display|have|appear)"
                    r"|not (?:currently |clearly |directly )?(?:visible|shown|displayed|present|available|found)"
                    r"|cannot (?:see|find)|unable to (?:see|find)",
                    s,
                    re.I,
                )
                and 5 <= len(s.split()) <= 100
            ),
            None,
        )
        if evidence:
            matches.append((t[0], t[1], box, evidence))
    return (matches[0], touch, lift) if len(matches) == 1 else None


def fingerprint(image):
    gray = image.convert("L")
    dh = np.asarray(gray.resize((9, 8), Image.Resampling.LANCZOS))
    ds = int.from_bytes(np.packbits(dh[:, 1:] > dh[:, :-1]).tobytes(), "big")
    small = np.asarray(gray.resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float32)
    freq = dctn(small, type=2, norm="ortho")[:8, :8].ravel()
    ph = int.from_bytes(np.packbits(freq > np.median(freq[1:])).tobytes(), "big")
    return (ds, ph)


class Images:
    def __init__(self):
        self.exact = set()
        self.near = []

    def add(self, img):
        self.exact.add(pixels(img))
        self.near.append(fingerprint(img))

    def matches(self, px, fp):
        return px in self.exact or any(
            (fp[0] ^ a).bit_count() <= 7 and (fp[1] ^ b).bit_count() <= 6 for a, b in self.near
        )


def held_out_images():
    images = Images()
    for name, spec in SOURCES["screenspot"]["files"].items():
        path = directory("screenspot") / name
        if "sha256" in spec:
            valid = sha(path) == spec["sha256"]
        else:
            payload = path.read_bytes()
            valid = hashlib.sha1(f"blob {len(payload)}\0".encode() + payload).hexdigest() == spec["git_blob"]
        if not valid:
            raise ValueError(f"ScreenSpot source digest mismatch: {name}")
    with zipfile.ZipFile(directory("screenspot") / "screenspotv2_image.zip") as screens:
        for name in screens.namelist():
            if name.lower().endswith((".png", ".jpg", ".jpeg")) and not name.startswith("__MACOSX"):
                with Image.open(io.BytesIO(screens.read(name))) as img:
                    images.add(img)
    prior = set()
    for part in ("sft-main-parts", "sft-6400-parts"):
        for domain in ("research", "app"):
            file = OUT / part / f"{domain}.jsonl"
            if file.exists():
                prior.update(r["image_path"] for r in read_lines(file) if r.get("image_path"))
    for file in sorted(prior):
        with Image.open(file) as img:
            images.add(img)
    return images


def build(limit):
    reservations, images = Reservations(), held_out_images()
    held_images = len(images.near)
    dest = DEST / "aitz-images"
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive()) as z:
        members = set(z.namelist())
        tests = {
            Path(n).parent.name for n in members if n.startswith("android_in_the_zoo/test/") and n.endswith(".json")
        }
        pools = defaultdict(list)
        for name in sorted(n for n in members if n.startswith(ROOT) and n.endswith(".json")):
            episode = Path(name).parent.name
            if episode in tests:
                continue
            for row in json.loads(z.read(name)):
                rel = ROOT + row["image_path"]
                if rel not in members or str(Path(rel).parent) != str(Path(name).parent):
                    continue
                with z.open(rel) as handle, Image.open(handle) as img:
                    size = img.size
                chosen = concept(row, size)
                if not chosen:
                    continue
                (kind, label, box, thought), touch, lift = chosen
                target_text = f'the text "{label}"' if kind == "text" else f"the {label} icon"
                if any(
                    reservations.blocked(t) for t in (target_text, label, row["instruction"], row["coat_action_desc"])
                ):
                    continue
                uid = f"{episode}/{row['step_id']}"
                pools[kind, normalized(label)].append(
                    (rank(uid), uid, episode, rel, target_text, thought, box, size, touch, lift)
                )
        # Cycle through target labels first; keep one distinct screen and one episode for every row.
        candidates = [pools[k] for k in sorted(pools, key=lambda k: rank(str(k)))]
        for pool in candidates:
            pool.sort()
        rows, episodes = [], set()
        for layer in zip_longest(*candidates):
            for c in layer:
                if not c or c[2] in episodes:
                    continue
                _, uid, episode, rel, target_text, thought, box, (width, height), touch, lift = c
                raw = z.read(rel)
                with Image.open(io.BytesIO(raw)) as img:
                    px, fp = pixels(img), fingerprint(img)
                if images.matches(px, fp):
                    continue
                digest = hashlib.sha256(raw).hexdigest()
                path = dest / (digest + ".png")
                if not path.exists() or sha(path) != digest:
                    with NamedTemporaryFile(dir=dest, delete=False) as tmp:
                        tmp.write(raw)
                    Path(tmp.name).replace(path)
                y, x, h, w = box
                point = [round(1000 * (x + w / 2) / width), round(1000 * (y + h / 2) / height)]
                prompt = (
                    "Locate the following target in the screenshot: "
                    + target_text
                    + "\nReturn its center as Answer: (x, y), with each coordinate normalized from 0 to 1000."
                )
                rows.append(
                    {
                        "domain": "app",
                        "source": "aitz",
                        "revision": REVISION,
                        "id": uid,
                        "group": "aitz/" + episode,
                        "image_path": str(path.resolve()),
                        "supervised_assistant_turns": [0],
                        "messages": [
                            {"role": "user", "content": prompt},
                            {
                                "role": "assistant",
                                "reasoning": thought,
                                "content": f"Answer: ({point[0]}, {point[1]})",
                            },
                        ],
                        "evidence": {
                            "split": "train",
                            "member": rel,
                            "element_bbox_yxhw": box,
                            "touch_yx": touch,
                            "lift_yx": lift,
                            "image_size_wh": [width, height],
                            "image_sha256": digest,
                            "rgb_sha256": px,
                            "reason_source": "verbatim pre-action coat_action_think sentence",
                        },
                    }
                )
                images.exact.add(px)
                images.near.append(fp)
                episodes.add(episode)
                if len(rows) == limit:
                    break
            if len(rows) == limit:
                break
    if not rows:
        raise ValueError("No supported train targets.")
    out = DEST / "gui.jsonl"
    with NamedTemporaryFile("w", dir=DEST, delete=False) as stream:
        for r in rows:
            stream.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")
    Path(stream.name).replace(out)
    audit = {
        "repo": REPO,
        "revision": REVISION,
        "archive_sha256": CHECKSUM,
        "split": "train",
        "rows": len(rows),
        "distinct_episodes": len(episodes),
        "subsets": dict(Counter(r["evidence"]["member"].split("/")[2] for r in rows)),
        "eligible_taps_after_text_exclusions": sum(map(len, pools.values())),
        "distinct_candidate_labels": len(pools),
        "reference_image_fingerprints": held_images,
        "reference_images": "All pinned ScreenSpot v2 PNG/JPEG members and previous application/research SFT images",
        "image_exclusion": "Equal decoded RGB pixels or both dHash64 Hamming distance <=7 and pHash64 Hamming distance <=6, also applied pairwise to accepted rows.",
        "text_exclusion": "Normalized exact match or word-trigram Jaccard >=0.8 against the frozen development/blind AppWorld instructions, all reserved AWM tasks, panel prompts and all ScreenSpot mobile instructions. Check the target, label, source goal and immediate action.",
        "sha256": sha(out),
    }
    with NamedTemporaryFile("w", dir=DEST, delete=False) as f:
        json.dump(audit, f, ensure_ascii=False, sort_keys=True, indent=2)
    Path(f.name).replace(DEST / "gui-audit.json")
    print(json.dumps(audit))  # noqa: T201


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=320)
    args = parser.parse_args()
    if not 1 <= args.limit <= 320:
        parser.error("Expected 1–320 rows")
    build(args.limit)
