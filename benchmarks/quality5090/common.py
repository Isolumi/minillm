"""One frozen input stream and one FP16 teacher across different runtime environments."""

import hashlib
import json
import math
from importlib.metadata import version
from pathlib import Path

import numpy as np

LOCK = Path(__file__).resolve().parents[1] / "nvfp4" / "holdout.json"
LOCK_SHA = "ac449e28604759777e8cfcbd94e81b02add45433de7daa5c16da926f1d98f0ca"
IDS_SHA = "9a590bbe468c4971af409387aaac3a7e917bcf6503ef5a8588b501128c84483b"
WINDOWS, LENGTH, START = 292, 1024, 128
ROWS, VOCAB, HIDDEN = LENGTH - START, 151936, 4096
PREFIX = START - 1  # Its last KV row is 126. Input 127 predicts the first graded label.


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def lock():
    if sha(LOCK) != LOCK_SHA:
        raise ValueError("This evaluation targets a different frozen study")
    return json.loads(LOCK.read_bytes())


def check_runtime(family, packages=None):
    study = lock()
    entry = study["family_settings"][family]
    observed = {} if packages is None else packages.copy()
    for key, expected in entry["runtime"]["packages"].items():
        if key not in observed:
            observed[key] = version(key)
        if observed[key] != expected:
            raise ValueError(f"{key} expected {expected}, found {observed[key]}")
    return entry["configuration"]


def verify_config(family, config, *, keys=None):
    # Rival environments run other Python versions without MiniLLM's dependencies.
    def portable(x):
        if isinstance(x, dict):
            return {k: portable(v) for k, v in x.items()}
        if isinstance(x, list):
            return [portable(v) for v in x]
        return Path(x).name if isinstance(x, str) and x.startswith("/") else x

    expected = lock()["family_settings"][family]["configuration"]
    actual = portable(config)
    fields = (set(expected) | set(actual)) if keys is None else set(keys)
    changed = [k for k in fields if k not in actual or actual[k] != expected.get(k)]
    if changed:
        raise ValueError(f"{family} configuration mismatch in {changed}")


def nvidia_shards(family):
    """The frozen engines use two distinct versions of the second shard."""
    # Same original files as comparison/stage.py, without importing its ML dependencies.
    expected = [
        "6c13ef7322f4e5460858782e32da7e34b6c6fa8148cbeb70abcd2b44455d43f0",
        "cf084e6b0e9f4bed9d15b6a454c34c0a1e8c4b74668db62b4063defc5a601c96",
    ]
    cfg = lock()["family_settings"][family]["configuration"]
    if "head_export" in cfg:
        expected[1] = cfg["head_export"]["shard_sha256"]
    return expected


def check_nvidia(directory, family):
    """Match both actual shards, including the calibrated replacement head where used."""
    cfg = lock()["family_settings"][family]["configuration"]
    if (
        "head_export" in cfg
        and json.loads((directory / "head.json").read_bytes()) != cfg["head_export"]
    ):
        raise ValueError("Different LM head export")
    expected = nvidia_shards(family)
    files = sorted(directory.glob("model*.safetensors"))
    if len(files) != 2 or [sha(p) for p in files] != expected:
        raise ValueError("NVIDIA checkpoint shard mismatch")
    return {p.name: digest for p, digest in zip(files, expected, strict=True)}


def array_sha(a):
    return hashlib.sha256(memoryview(np.ascontiguousarray(a)).cast("B")).hexdigest()


def load_ids(directory):
    ids = np.load(directory / "ids.npy", allow_pickle=False)
    if (
        ids.shape != (WINDOWS, LENGTH)
        or ids.dtype != np.int64
        or array_sha(ids) != IDS_SHA
    ):
        raise ValueError("WikiText token IDs changed")
    if (
        ids.min() < 0
        or ids.max() >= VOCAB
        or np.isin(ids, lock()["protocol"]["stop_ids"]).any()
    ):
        raise ValueError("Invalid WikiText labels or stop token in trace")
    return ids


def compare(teacher, target, labels, selected=None, *, predictions=None):
    """Compute matched conditional losses in nats before any forced decision."""
    import torch

    if target.shape != teacher.shape or target.shape != (len(labels), VOCAB):
        raise ValueError("Need one complete target distribution per label")
    if selected is not None and selected.shape != labels.shape:
        raise ValueError("Wrong number of runtime decisions")
    p, q = teacher.float().log_softmax(-1), target.float().log_softmax(-1)
    a, b = teacher.argmax(-1), target.argmax(-1)
    choice = b if selected is None else selected
    if predictions is not None:
        predictions.append(torch.stack([a, b, choice]))
    return torch.stack(
        [
            -p.gather(1, labels[:, None]).mean(),
            -q.gather(1, labels[:, None]).mean(),
            (p.exp() * (p - q)).sum(-1).mean(),
            (a == labels).sum(),
            (b == labels).sum(),
            (choice == labels).sum(),
            (b == a).sum(),
            (choice == a).sum(),
            (choice != b).sum(),
        ]
    )


FIELDS = (
    "fp16_nll",
    "nll",
    "kl_from_fp16",
    "fp16_correct",
    "dense_correct",
    "selected_correct",
    "dense_matches",
    "selected_matches",
    "selected_differs",
)


def validate_row(row):
    if set(row) != set(FIELDS) or not all(math.isfinite(x) for x in row.values()):
        raise ValueError("Non-finite or incomplete scores")
    if min(row[k] for k in FIELDS[:3]) < -1e-6:
        raise ValueError("Negative loss or divergence")
    if any(type(row[k]) is not int or not 0 <= row[k] <= ROWS for k in FIELDS[3:]):
        raise ValueError("Invalid prediction counts")
    for field in ("correct", "matches"):
        if (
            abs(row["dense_" + field] - row["selected_" + field])
            > row["selected_differs"]
        ):
            raise ValueError("Inconsistent dense and selected predictions")
    for kind in ("selected", "dense"):
        if (
            abs(row[kind + "_correct"] - row["fp16_correct"])
            > ROWS - row[kind + "_matches"]
        ):
            raise ValueError("Top-1 agreement contradicts the accuracy counts")


class Evaluation:
    """Score each window once. Keep small per-window statistics and discard raw logits."""

    def __init__(self, directory, family, mode, evidence):
        self.root = directory
        self.ids = load_ids(directory)
        teacher = json.loads((directory / "teacher.json").read_bytes())
        if teacher["lock"] != LOCK_SHA or teacher["ids"] != IDS_SHA:
            raise ValueError("Wrong FP16 reference")
        self.teacher = teacher
        self.states = np.load(
            directory / "states.npy", mmap_mode="c", allow_pickle=False
        )
        self.weight = np.load(directory / "head.npy", mmap_mode="c", allow_pickle=False)
        for name, a, shape in (
            ("states", self.states, (WINDOWS, ROWS, HIDDEN)),
            ("head", self.weight, (VOCAB, HIDDEN)),
        ):
            if (
                a.shape != shape
                or a.dtype != np.float16
                or array_sha(a) != teacher[name]
            ):
                raise ValueError(f"FP16 {name} changed")
        self.meta = {
            "family": family,
            "mode": mode,
            "lock": LOCK_SHA,
            "ids": IDS_SHA,
            "reference": sha(directory / "teacher.json"),
            "evidence": evidence,
        }
        self.head = None
        self.digests = [hashlib.sha256() for _ in range(3)]
        self.rows = []
        self.dest = directory / (family + ".json")
        if self.dest.exists():
            raise FileExistsError(self.dest)

    def accept(self, i, logits, selected=None):
        import torch

        if i != len(self.rows) or not 0 <= i < WINDOWS:
            raise ValueError("Window order changed")
        if self.head is None:
            self.head = torch.from_numpy(self.weight).cuda()
        if selected is not None and ((selected < 0) | (selected >= VOCAB)).any():
            raise ValueError("Missing or invalid greedy predictions")
        if not callable(logits) and logits.shape != (ROWS, VOCAB):
            raise ValueError("Unexpected logits dimension")
        ref = torch.from_numpy(self.states[i]).cuda()
        labels = torch.from_numpy(self.ids[i, START:]).cuda()
        parts = []
        predictions = []
        for j in range(0, ROWS, 128):
            span = slice(j, j + 128)
            target = logits(span) if callable(logits) else logits[span]
            parts.append(
                compare(
                    ref[span] @ self.head.T,
                    target,
                    labels[span],
                    None if selected is None else selected[span],
                    predictions=predictions,
                )
            )
        scores = torch.stack(parts).sum(0)
        scores[:3] /= len(parts)
        values = scores.tolist()
        row = dict(zip(FIELDS, values[:3] + list(map(int, values[3:])), strict=True))
        validate_row(row)
        top = torch.cat(predictions, dim=1).to(torch.int32).cpu().numpy()
        for stream, ids in zip(self.digests, top, strict=True):
            stream.update(ids.tobytes())
        self.rows.append(row)
        if i == 0 or (i + 1) % 32 == 0 or i + 1 == WINDOWS:
            print(
                self.meta["family"],
                i + 1,
                "of",
                WINDOWS,
                "NLL",
                round(row["nll"], 6),
                flush=True,
            )

    def finish(self):
        if len(self.rows) != WINDOWS:
            raise ValueError(
                f"Incomplete teacher-forced run with {len(self.rows)} windows"
            )
        total = sum(row["fp16_correct"] for row in self.rows)
        ppl = math.exp(math.fsum(r["fp16_nll"] for r in self.rows) / WINDOWS)
        if total != self.teacher["fp16_correct"] or not math.isclose(
            ppl, self.teacher["fp16_perplexity"], rel_tol=2e-7
        ):
            raise ValueError(f"Teacher scores changed, got {ppl} and {total}")
        self.meta["evidence"]["top1_sha256"] = dict(
            zip(
                ("fp16", "dense", "selected"),
                [s.hexdigest() for s in self.digests],
                strict=True,
            )
        )
        with self.dest.open("x") as f:
            json.dump({**self.meta, "windows": self.rows}, f, allow_nan=False)
            f.write("\n")
        print(
            self.meta["family"],
            "perplexity",
            math.exp(math.fsum(r["nll"] for r in self.rows) / WINDOWS),
            flush=True,
        )
