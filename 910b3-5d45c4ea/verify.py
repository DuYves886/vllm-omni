"""Check the archived RGBA outputs and the recorded MLP projection digests."""

import hashlib
import json
import re
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageChops

ROOT = Path(__file__).resolve().parent
SHA = "5d45c4eae7c82d83ea1d82bbcbf81d6e060899e4"
REFERENCE = "ee5fd74291c047b63fac43a36a71dc42dab83bcdf1c60c8a1275cf19d0491ebf"
ARMS = ("packed", "split")
PHASES = ("before", "after")
DISTILL_KEYS = {f"{i}.{name}" for i in range(32) for name in ("gate_layer", "proj")}
PEFT_KEYS = {
    f"transformer.transformer_blocks.{i}.img_mlp.{name}" for i in range(32) for name in ("gate_layer", "proj")
}
PEFT_PAIRS = {
    "packed_vs_split": ("packed", "split"),
    "base_vs_packed": ("base", "packed"),
    "base_vs_split": ("base", "split"),
    "base_repeat": ("base", "base_after"),
    "packed_repeat": ("packed", "packed_repeat"),
    "split_repeat": ("split", "split_repeat"),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def record(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    require(data["source_sha"] == SHA, f"{path.name}: source SHA")
    return data


def result(path):
    data = record(path)
    require(data["passed"] is True and data["errors"] == [], f"{path.name}: result status")
    return data


@lru_cache(maxsize=16)
def image(path):
    with Image.open(path) as im:
        require((im.mode, im.size) == ("RGBA", (512, 512)), f"{path.name}: output format")
        return im.copy()


def pixel_stats(first, second):
    delta = ImageChops.difference(image(first), image(second))
    bins = [sum(delta_hist) for delta_hist in zip(*(ch.histogram() for ch in delta.split()))]
    values = sum(bins)
    stats = {
        "max_abs": max(v for v, count in enumerate(bins) if count),
        "mean_abs": sum(v * count for v, count in enumerate(bins)) / values,
        "differing_channel_values": values - bins[0],
        "total_channel_values": values,
        "comparison_mode": "RGBA",
    }
    mask = delta.getchannel("A")
    for ch in ("R", "G", "B"):
        mask = ImageChops.lighter(mask, delta.getchannel(ch))
    return stats, values // 4 - mask.histogram()[0]


def verify_pixels():
    ref = ROOT / "reference.png"
    require(hashlib.sha256(ref.read_bytes()).hexdigest() == REFERENCE, "Reference PNG checksum")
    with Image.open(ref) as im:
        require((im.mode, im.size) == ("RGB", (512, 512)), "Reference image format")
        im.verify()
    for tp in (1, 2):
        folder = ROOT / f"distill-tp{tp}"
        stats, changed = pixel_stats(*(folder / arm / "edit.png" for arm in ARMS))
        stats.update(original_mode="RGBA", differing_pixels=changed, total_pixels=512 * 512)
        require(stats == result(folder / "results.json")["pixels"] and changed == 0, f"Distill TP{tp}: RGBA")
        folder = ROOT / f"peft-tp{tp}"
        expected = result(folder / "results.json")["pixels"]
        require(set(expected) == set(PEFT_PAIRS), f"PEFT TP{tp}: comparison labels")
        for label, arms in PEFT_PAIRS.items():
            stats, changed = pixel_stats(*(folder / f"tp{tp}" / arm / "edit.png" for arm in arms))
            require(stats == expected[label], f"PEFT TP{tp}: {label} pixel metrics")
            require((changed > 0) == label.startswith("base_vs_"), f"PEFT TP{tp}: {label} adapter effect")


def ranks(backend):
    records = {}
    for tp in (1, 2):
        folder = ROOT / f"{backend}-tp{tp}"
        if backend == "peft":
            folder = folder / f"tp{tp}"
        for rank in range(tp):
            for arm in ARMS:
                label = f"{backend}/TP{tp}/{arm}/rank{rank}"
                row = record(folder / arm / f"rank-{rank}.json")
                require((row["tp"], row["rank"]) == (tp, rank), f"{label}: TP/rank")
                if backend == "peft":
                    require(row["arm"] == arm, f"{label}: arm")
                records[tp, rank, arm] = row
    return records


def digest(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def verify_distill():
    rows = ranks("distill")
    for (tp, rank, arm), row in rows.items():
        for phase in PHASES:
            hashes = row[phase]
            label = f"Distill TP{tp}/{arm}/rank{rank}/{phase}"
            require(set(hashes) == DISTILL_KEYS, f"{label}: projection names")
            for key, parts in hashes.items():
                require(len(parts) == 2 // tp and all(map(digest, parts)), f"{label}/{key}: digest list")
            require(hashes == rows[tp, rank, "split"][phase], f"{label}: packed/split")
        for key in DISTILL_KEYS:
            require(
                row["before"][key] != row["after"][key], f"Distill TP{tp}/{arm}/rank{rank}/{key}: unchanged"
            )
    summary = []
    extra_comparisons = 0
    for rank in (0, 1):
        for phase in PHASES:
            ref = rows[1, 0, "split"][phase]
            shard = rows[2, rank, "packed"][phase]
            differing = sorted(key for key in DISTILL_KEYS if shard[key] != [ref[key][rank]])
            require(not differing, f"Distill original cross-check: rank{rank}/{phase}")
            summary.append(
                dict(
                    rank=rank,
                    phase=phase,
                    row_start=6144 * rank,
                    row_stop=6144 * (rank + 1),
                    match=len(DISTILL_KEYS),
                    total=len(DISTILL_KEYS),
                    differing=differing,
                )
            )
            for arm in ARMS:
                ref = rows[1, 0, arm][phase]
                shard = rows[2, rank, arm][phase]
                for key in DISTILL_KEYS:
                    require(shard[key] == [ref[key][rank]], f"Distill {arm}/rank{rank}/{phase}/{key}")
                    extra_comparisons += 1
    require(summary == result(ROOT / "distill-cross.json")["shards"], "Distill archived cross summary")
    return sum(r["total"] for r in summary), extra_comparisons


def verify_peft():
    rows = ranks("peft")
    for (tp, rank, arm), row in rows.items():
        label = f"PEFT TP{tp}/{arm}/rank{rank}"
        require(set(row["factors"]) == PEFT_KEYS, f"{label}: projection names")
        for key, v in row["factors"].items():
            require(
                v["a_shape"] == [32, 4096] and v["b_shape"] == [12288 // tp, 32], f"{label}/{key}: shapes"
            )
            require(all(digest(v[k]) for k in ("a", "b")), f"{label}/{key}: factor digests")
            require(v["a"] == v["a_reference"] and v["b"] == v["b_reference"], f"{label}/{key}: references")
            require(
                len(v["b_segments"]) == 2 // tp and all(map(digest, v["b_segments"])),
                f"{label}/{key}: B segments",
            )
        require(row["factors"] == rows[tp, rank, "split"]["factors"], f"{label}: packed/split")
    count = 0
    for arm in ARMS:
        ref = rows[1, 0, arm]["factors"]
        for rank in (0, 1):
            for key, v in rows[2, rank, arm]["factors"].items():
                segment = ref[key]["b_segments"][rank]
                require(
                    v["a"] == ref[key]["a"] and v["b"] == segment and v["b_segments"] == [segment],
                    f"PEFT {arm}/rank{rank}/{key}: TP1 vs TP2",
                )
                count += 1
    cross = result(ROOT / "peft-cross.json")
    require(
        (
            cross["checked_projections"],
            cross["checked_rank_format_projection_combinations"],
            cross["shard_rows"],
        )
        == (len(PEFT_KEYS), count, 6144),
        "PEFT archived cross summary",
    )
    return count


if __name__ == "__main__":
    verify_pixels()
    original, extra = verify_distill()
    peft = verify_peft()
    print("PASS: 1 input PNG, 16 output PNGs, 14 RGBA comparisons")
    print(
        f"PASS: Distill {original} original cross-format and {extra} additional same-format shard comparisons"
    )
    print(f"PASS: PEFT {peft} rank/format/projection combinations")
