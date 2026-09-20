#!/usr/bin/env python3
import audit_monitor
# ^ MUST be the first statement (Data Integrity Policy, Rule I.1); nothing may precede it.
# ----------------------------------------------------------------------------------------
# MRIxFields2026 Task 3 -- audited, one-command reproduction of the submitted model
# (validation leaderboard 9780368 "mc_ssim_slice_avg_tta", test-phase image
# docker.synapse.org/syn76236366/task3:v2, team inzva_mri).
#
# The first two lines above are what the official runtime monitor requires of the training
# entry program; nothing may run before them, so this file has no module docstring and no
# `from __future__` import. Run it from inside experiment-pipeline/ with an unbuffered
# interpreter, exactly as the audit README shows:
#
#     python3 -u train_task3_audit.py --raw-dir <NIfTI root> --preprocessed-dir <local dir> \
#         --output-dir <runs dir> --mirror-dir <persistent log dir>
#
# Stages, in order (each is skipped when its outputs already exist, and each training
# stage resumes from its own latest checkpoint):
#
#   preprocess  original NIfTI -> 2D axial slices (72..291) as npz, retro_train + pro_train
#   stage1      configs/task3_audit_stage1_pretrain_finetune.toml
#               30k-step masked-image pretraining on 1,939 unpaired retrospective volumes,
#               then 25 supervised epochs on the 3 paired prospective subjects (1-channel)
#   widen       stage-1 e25 -> widened4_from_e25.pt (first conv 1 -> 4 input channels, zero-init)
#   stage2      configs/task3_audit_stage2_multicontrast_ssim_slice.toml
#               8 epochs, 4-channel multi-contrast input, L1 + 0.5 SSIM + 0.05 LPIPS,
#               axial-position conditioning, from the widened checkpoint
#   average     mean of stage-2 epochs 6, 7, 8 -> avg_e6_e8.pt  (the submitted weights)
#   export      weights-only task3_final_weights.pt, checksums of every checkpoint,
#               data-split.md, environment record
#   predict     the validation-phase ZIP with 4-flip TTA (scripts/make_task3_submission.py),
#               for the consistency check against the leaderboard entry
#
# The official audit tools write to ./audit-logs (hash-chained; one file per process, so
# every DataLoader worker has its own). Those and ./console-logs are mirrored to
# --mirror-dir every --mirror-interval seconds and once more at the end of main(); after
# the process has exited, run audit_mirror.py once more to pick up the .log -> .log.csv
# rename the tools perform at exit (the Colab notebook does this in the same cell).
# ----------------------------------------------------------------------------------------
import argparse
import datetime as _dt
import hashlib
import json
import os
import pickle
import platform
import subprocess
import sys
import time
import zipfile
from pathlib import Path

PIPELINE = Path(__file__).resolve().parent
ROOT = PIPELINE.parent
for entry in (str(ROOT), str(PIPELINE)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

STAGE1 = PIPELINE / "configs" / "task3_audit_stage1_pretrain_finetune.toml"
STAGE2 = PIPELINE / "configs" / "task3_audit_stage2_multicontrast_ssim_slice.toml"
ALL_STAGES = ("preprocess", "stage1", "widen", "stage2", "average", "export", "predict")
EFFECTIVE_BATCH = 64
#: Retrospective volumes per (modality, field) in the release the model was trained on.
EXPECTED_RETRO_VOLUMES = 1939
EXPECTED_PRO_SUBJECTS = ("0006", "0007", "0009")
#: --smoke restricts everything to these two fields (2 directed pairs instead of 20).
SMOKE_FIELDS = ("0.1T", "1.5T")


class Tee:
    """Duplicate a stream into a file so the console log survives the session."""

    def __init__(self, stream, handle) -> None:
        self.stream, self.handle = stream, handle

    def write(self, data) -> int:
        self.stream.write(data)
        self.handle.write(data)
        return len(data)

    def flush(self) -> None:
        self.stream.flush()
        self.handle.flush()

    def __getattr__(self, name):
        return getattr(self.stream, name)


def stamp() -> str:
    return _dt.datetime.now().strftime("%Y%m%d_%H%M%S")


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def run(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=120).stdout.strip()
    except Exception as exc:  # noqa: BLE001
        return f"<{type(exc).__name__}: {exc}>"


# ---------------------------------------------------------------------------- arguments
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audited reproduction of mc_ssim_slice_avg_tta")
    parser.add_argument("--stages", nargs="+", choices=ALL_STAGES + ("all",), default=["all"])
    parser.add_argument("--raw-dir", type=Path, default=None,
                        help="dataset root holding training_prospective/, training_retrospective/ "
                             "(and validating_prospective/ for --stages predict), each as "
                             "{modality}/{field}/*.nii.gz. Needed by preprocess and predict.")
    parser.add_argument("--preprocessed-dir", type=Path, required=True,
                        help="where the npz slices are (or will be written). Local disk.")
    parser.add_argument("--staging-dir", type=Path, default=None,
                        help="preprocess: local scratch for one volume at a time when --raw-dir "
                             "is a network/Drive mount (default <preprocessed-dir>/../staging)")
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="runs directory: <output-dir>/<experiment name>/artifacts/*.pt")
    parser.add_argument("--mirror-dir", type=Path, default=None,
                        help="persistent copy of audit-logs/ and console-logs/ (a Drive folder)")
    parser.add_argument("--mirror-interval", type=float, default=120.0)
    parser.add_argument("--micro-batch", type=int, default=0,
                        help="slices per forward pass; 0 = pick from GPU memory. The optimizer "
                             f"always steps on {EFFECTIVE_BATCH} slices (gradient accumulation).")
    parser.add_argument("--workers", type=int, default=0, help="DataLoader workers; 0 = auto")
    parser.add_argument("--preprocess-workers", type=int, default=0, help="0 = auto")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--no-resume", action="store_true",
                        help="ignore existing checkpoints of a stage (its output dir must then be empty)")
    parser.add_argument("--average-epochs", default="6,7,8",
                        help="stage-2 epochs whose weights are averaged (submission: 6,7,8)")
    parser.add_argument("--reference-weights", type=Path, default=None,
                        help="export: the shipped task3.pt to compare the reproduced weights against")
    parser.add_argument("--smoke", action="store_true",
                        help="plumbing test on 2 volumes per domain, 20 pretraining steps, 2 epochs")
    args = parser.parse_args()
    if "all" in args.stages:
        args.stages = list(ALL_STAGES)
    if args.staging_dir is None:
        args.staging_dir = args.preprocessed_dir.parent / "staging"
    # Absolute paths throughout: the pipeline resolves a relative output_dir against the
    # config file's directory, and the data modules against the cwd, which differ.
    for name in ("raw_dir", "preprocessed_dir", "staging_dir", "output_dir", "mirror_dir",
                 "reference_weights"):
        value = getattr(args, name)
        if value is not None:
            setattr(args, name, Path(value).expanduser().resolve())
    return args


def auto_micro_batch(device: str) -> int:
    import torch

    if not torch.cuda.is_available() or not device.startswith("cuda"):
        return 4
    total = torch.cuda.get_device_properties(torch.device(device)).total_memory / 1e9
    # Estimate: ~0.35 GB of activations per 368x448 slice under AMP (InstanceNorm runs
    # in fp32), so 64 slices want ~24 GB plus the LPIPS network and the optimizer state.
    if total >= 38:
        return 64
    if total >= 22:
        return 32
    if total >= 14:
        return 16
    return 8


# ---------------------------------------------------------------------------- environment
def record_environment(args: argparse.Namespace, mirror: Path | None, micro: int, workers: int) -> None:
    import torch

    lines = [
        f"recorded          : {_dt.datetime.now().isoformat()}",
        f"command           : {' '.join(sys.argv)}",
        f"stages            : {args.stages}",
        f"python            : {sys.version.split()[0]} ({platform.platform()})",
        f"torch             : {torch.__version__}  cuda {torch.version.cuda}  cudnn {torch.backends.cudnn.version()}",
        f"gpu               : {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'}",
        f"gpu memory (GB)   : {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f}" if torch.cuda.is_available() else "gpu memory (GB)   : -",
        f"cpu count         : {os.cpu_count()}",
        f"micro batch       : {micro}  x accumulation {EFFECTIVE_BATCH // micro} = effective {EFFECTIVE_BATCH}",
        f"dataloader workers: {workers}",
        f"repo commit       : {run(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'])}",
        f"pipeline commit   : {run(['git', '-C', str(PIPELINE), 'rev-parse', 'HEAD'])}",
        f"audit_monitor.py  : sha256 {sha256_of(PIPELINE / 'audit_monitor.py')}",
        f"audit_utils.py    : sha256 {sha256_of(PIPELINE / 'audit_utils.py')}",
        f"audit_dataset.py  : sha256 {sha256_of(PIPELINE / 'audit_dataset.py')}",
        "",
        "--- nvidia-smi ---",
        run(["nvidia-smi"]),
        "",
        "--- pip freeze ---",
        run([sys.executable, "-m", "pip", "freeze"]),
    ]
    text = "\n".join(lines) + "\n"
    for directory in filter(None, (mirror, PIPELINE / "console-logs")):
        directory.mkdir(parents=True, exist_ok=True)
        (directory / f"environment_{stamp()}.txt").write_text(text, encoding="utf-8")
    print("\n".join(lines[:14]), flush=True)


# ---------------------------------------------------------------------------- preprocess
def stage_preprocess(args: argparse.Namespace, workers: int) -> None:
    from scripts.preprocess import SLICE_END, SLICE_START, _list_nifti_files, run_extract_slices
    from mrixfields.data.utils import FIELD_STRENGTHS, MODALITIES

    if args.raw_dir is None:
        raise SystemExit("--raw-dir is required for the preprocess stage")
    retro = sum(len(_list_nifti_files(args.raw_dir, "Training_retrospective", m, f))
                for m in MODALITIES for f in FIELD_STRENGTHS)
    pro = sum(len(_list_nifti_files(args.raw_dir, "Training_prospective", m, f))
              for m in MODALITIES for f in FIELD_STRENGTHS)
    print(f"raw volumes under {args.raw_dir}: retrospective {retro}, prospective {pro}", flush=True)
    if not args.smoke and retro != EXPECTED_RETRO_VOLUMES:
        print(f"WARNING: expected {EXPECTED_RETRO_VOLUMES} retrospective volumes (the release the "
              f"submitted model was trained on), found {retro}. Continuing.", flush=True)
    if pro != 45:
        print(f"WARNING: expected 45 prospective training volumes (3 subjects x 15 domains), "
              f"found {pro}.", flush=True)

    found_pro = sorted({p.name.removesuffix(".nii.gz").rsplit("_", 1)[1]
                        for m in MODALITIES for f in FIELD_STRENGTHS
                        for p in _list_nifti_files(args.raw_dir, "Training_prospective", m, f)})
    if tuple(found_pro) != EXPECTED_PRO_SUBJECTS:
        print(f"WARNING: prospective training subjects {found_pro}, the submitted model used "
              f"{list(EXPECTED_PRO_SUBJECTS)}", flush=True)
    namespace = argparse.Namespace(
        data_dir=str(args.raw_dir), output_dir=str(args.preprocessed_dir),
        splits=["retro_train", "pro_train"], modalities=None,
        fields=list(SMOKE_FIELDS) if args.smoke else None, debug=False,
        skip_existing=True, dtype="float32", max_subjects=2 if args.smoke else None,
        workers=workers, staging_dir=str(args.staging_dir),
    )
    started = time.time()
    run_extract_slices(namespace)
    per_volume = SLICE_END - SLICE_START
    print(f"preprocess: done in {(time.time() - started) / 60:.1f} min "
          f"({per_volume} slices per volume)", flush=True)


# ---------------------------------------------------------------------------- training
def latest_checkpoint(artifacts: Path, phase: str) -> tuple[Path, int] | None:
    """Newest resumable checkpoint of ``phase``; a checkpoint that will not load (a
    session died mid-write) is set aside so the previous one is used instead."""
    import torch

    candidates = []
    for path in artifacts.glob(f"task3_unet_{phase}_*.pt"):
        try:
            candidates.append((int(path.stem.rsplit("_", 1)[1]), path))
        except ValueError:
            continue
    for progress, path in sorted(candidates, reverse=True):
        try:
            payload = torch.load(path, map_location="cpu", weights_only=False)
        except (RuntimeError, EOFError, zipfile.BadZipFile, pickle.UnpicklingError) as exc:
            # A truncated file (the session ended mid-write). An OSError is left to
            # propagate: a Drive mount hiccup is not a reason to discard a checkpoint.
            broken = path.with_suffix(".pt.corrupt")
            print(f"WARNING: {path.name} does not load ({type(exc).__name__}); "
                  f"renaming to {broken.name}", flush=True)
            path.rename(broken)
            continue
        if isinstance(payload, dict) and payload.get("phase") == phase and "optimizer" in payload:
            return path, progress
    return None


def run_training(config_path: Path, overrides: dict, resume: bool) -> dict:
    import tomllib

    from eval_pipeline.cli import _add_default_import_roots, _run_stages
    from eval_pipeline.core.config import parse_experiment_config

    with config_path.open("rb") as handle:
        raw = tomllib.load(handle)
    for dotted, value in overrides.items():
        section, *keys = dotted.split(".")
        node = raw.setdefault(section, {})
        for key in keys[:-1]:
            node = node.setdefault(key, {})
        node[keys[-1]] = value
    config = parse_experiment_config(raw, config_path=config_path)
    _add_default_import_roots(config)
    print(f"--- {config.name}: overrides {json.dumps(overrides, default=str)}", flush=True)
    return _run_stages(config, ["training"])


def stage_train(config_path: Path, args: argparse.Namespace, micro: int, workers: int,
                extra: dict) -> Path:
    """Run one training config to completion, resuming if it was interrupted.

    Returns the final fine-tune checkpoint. The config's epoch count decides when the
    stage is complete; a matching ``task3_unet_finetune_<epochs>.pt`` short-circuits.
    """
    import tomllib

    with config_path.open("rb") as handle:
        raw = tomllib.load(handle)
    name = raw["experiment"]["name"]
    epochs = int(extra.get("training.params.epochs", raw["training"]["params"]["epochs"]))
    artifacts = args.output_dir / name / "artifacts"
    final = artifacts / f"task3_unet_finetune_{epochs}.pt"
    if final.is_file() and not args.no_resume:
        print(f"{name}: complete ({final})", flush=True)
        return final

    overrides = {
        "experiment.output_dir": str(args.output_dir),
        "experiment.device": args.device,
        "data.params.data_dir": str(args.raw_dir or args.preprocessed_dir),
        "data.params.preprocessed_dir": str(args.preprocessed_dir),
        "data.params.num_workers": workers,
        "data.params.batch_size": micro,
        "training.params.accumulation_steps": EFFECTIVE_BATCH // micro,
        **extra,
    }
    if not args.no_resume and artifacts.is_dir():
        found = latest_checkpoint(artifacts, "finetune") or latest_checkpoint(artifacts, "pretrain")
        if found is not None:
            path, progress = found
            overrides["training.params.resume_from"] = str(path)
            overrides["tracking.params.resume"] = True
            print(f"{name}: resuming from {path.name}", flush=True)
    result = run_training(config_path, overrides, resume="training.params.resume_from" in overrides)
    print(json.dumps(result, indent=2, default=str), flush=True)
    checkpoint = Path(result["training"]["finetune"]["checkpoint"])
    if not checkpoint.is_file():
        raise SystemExit(f"{name}: expected checkpoint {checkpoint} was not written")
    return checkpoint


def stage_widen(args: argparse.Namespace, seed_checkpoint: Path) -> Path:
    import torch

    from scripts.widen_input_channels import FIRST_CONV, widen

    target = seed_checkpoint.parent / f"widened4_from_e{seed_checkpoint.stem.rsplit('_', 1)[1]}.pt"
    if target.is_file():
        print(f"widen: exists ({target})", flush=True)
        return target
    payload = torch.load(seed_checkpoint, map_location="cpu", weights_only=False)
    widened = widen(payload["model"], 4)
    # Weights only: the optimizer moments are shaped for the 1-channel first convolution.
    torch.save({"model": widened, "widened_from": str(seed_checkpoint)}, target)
    print(f"widen: {FIRST_CONV} {tuple(payload['model'][FIRST_CONV].shape)} -> "
          f"{tuple(widened[FIRST_CONV].shape)} -> {target}", flush=True)
    return target


def stage_average(args: argparse.Namespace, artifacts: Path, epochs: list[int]) -> Path:
    import torch

    target = artifacts / f"avg_e{epochs[0]}_e{epochs[-1]}.pt"
    if target.is_file():
        print(f"average: exists ({target})", flush=True)
        return target
    members = [artifacts / f"task3_unet_finetune_{e}.pt" for e in epochs]
    missing = [m for m in members if not m.is_file()]
    if missing:
        raise SystemExit(f"average: missing {missing}")
    states = [torch.load(m, map_location="cpu", weights_only=False)["model"] for m in members]
    keys = set(states[0])
    if any(set(s) != keys for s in states):
        raise SystemExit("average: members disagree on tensor names")
    averaged = {}
    for key in sorted(keys):
        reference = states[0][key]
        if not reference.is_floating_point():
            averaged[key] = reference.clone()  # integer buffers are counters, not weights
            continue
        acc = torch.zeros_like(reference, dtype=torch.float64)
        for state in states:
            acc += state[key].to(torch.float64) / len(states)
        averaged[key] = acc.to(reference.dtype)
    torch.save({"model": averaged, "members": [str(m) for m in members]}, target)
    print(f"average: mean of {[m.name for m in members]} -> {target} "
          f"({len(averaged)} tensors)", flush=True)
    return target


# ---------------------------------------------------------------------------- export
def write_data_split(preprocessed: Path, target: Path, raw_dir: Path | None) -> None:
    """data-split.md from the files actually on disk, not from a hand-written list."""
    from mrixfields.data.utils import FIELD_STRENGTHS, MODALITIES

    def subjects(split: str, modality: str, field: str) -> list[str]:
        folder = preprocessed / split / modality / field
        if not folder.is_dir():
            return []
        ids = {"_".join(p.stem.split("_")[-3:-1]) for p in folder.glob("*.npz")}
        return sorted(ids)

    lines = ["# Task 3 data split -- team inzva_mri", "",
             "Generated by train_task3_audit.py from the preprocessed slice directory the "
             "audited run read from; every subject id below appears in the dataset-access log.",
             "", "## Training subject list", "",
             "### Paired prospective subjects (`Training_prospective`, split `pro_train`)", ""]
    pro = {}
    for m in MODALITIES:
        for f in FIELD_STRENGTHS:
            pro[(m, f)] = subjects("pro_train", m, f)
    all_pro = sorted(set().union(*pro.values()))
    lines.append(f"{len(all_pro)} subject(s), each at all 15 (modality, field) domains, used for "
                 f"the supervised fine-tunes (stage 1 epochs 1-25 and stage 2 epochs 1-8): "
                 f"**{', '.join(all_pro)}**")
    lines += ["", "| modality | field | subjects |", "|---|---|---|"]
    for (m, f), ids in pro.items():
        lines.append(f"| {m} | {f} | {', '.join(ids)} |")
    lines += ["", "### Unpaired retrospective volumes (`Training_retrospective`, split `retro_train`)", "",
              "Used only by the masked-image pretraining (stage 1, 30,000 steps). One field per "
              "subject; a subject id may recur across modalities.", "",
              "| modality | field | volumes | subject ids |", "|---|---|---|---|"]
    total = 0
    for m in MODALITIES:
        for f in FIELD_STRENGTHS:
            ids = subjects("retro_train", m, f)
            total += len(ids)
            lines.append(f"| {m} | {f} | {len(ids)} | {', '.join(ids)} |")
    lines += ["", f"Total: **{total} volumes**, slices 72..291 of each (220 per volume).", "",
              "## Validation subject list", "",
              "No paired subject was held out: only three paired subjects exist and the submitted "
              "model was trained on all three (removing one costs a third of the supervision). "
              "The per-epoch `[Validation]` records in the training log are therefore computed on a "
              "fixed, evenly strided, *unaugmented* subset of the training slices (2,400 slices; "
              "1,024 retrospective slices with a fixed mask during pretraining). They show the "
              "loss and SSIM evolving continuously; they are not a held-out estimate.", "",
              "The challenge's own validation split (`Validating_prospective`, 15 subjects: "
              "0001-0005, 0008, 0010-0018; one source field per subject, no targets) was used "
              "only to produce the leaderboard submission -- never for training, tuning, "
              "checkpoint selection or early stopping. Checkpoints were chosen by the public "
              "leaderboard score of full submissions (see submission_record.md).", "",
              "The withdrawn `Training_prospective.zip` (the fully paired data of the 20 "
              "travelling volunteers) was never downloaded or used by this team.", ""]
    target.write_text("\n".join(lines), encoding="utf-8")
    print(f"export: wrote {target}", flush=True)


def stage_export(args: argparse.Namespace, final: Path, mirror: Path | None) -> None:
    import torch

    export_dir = args.output_dir / "export"
    export_dir.mkdir(parents=True, exist_ok=True)
    state = torch.load(final, map_location="cpu", weights_only=False)["model"]
    weights = export_dir / "task3_final_weights.pt"
    torch.save({"model": state}, weights)
    back = torch.load(weights, map_location="cpu", weights_only=True)["model"]
    assert set(back) == set(state) and all(torch.equal(back[k], state[k]) for k in state)
    print(f"export: {final.name} -> {weights} ({len(state)} tensors, "
          f"{weights.stat().st_size / 1e6:.1f} MB)", flush=True)

    if args.reference_weights and args.reference_weights.is_file():
        reference = torch.load(args.reference_weights, map_location="cpu", weights_only=True)
        reference = reference.get("model", reference)
        same_keys = set(reference) == set(state)
        drift = {k: float((reference[k].float() - state[k].float()).abs().max())
                 for k in state if k in reference and reference[k].shape == state[k].shape}
        report = {"reference": str(args.reference_weights), "same_tensor_names": same_keys,
                  "max_abs_diff": max(drift.values()) if drift else None,
                  "mean_of_max_abs_diff": sum(drift.values()) / len(drift) if drift else None,
                  "note": "a re-run on different hardware is not expected to be bit-identical; "
                          "the consistency check is the leaderboard score of the predict stage"}
        (export_dir / "reference_comparison.json").write_text(json.dumps(report, indent=2))
        print(f"export: vs shipped weights: {report}", flush=True)

    checksums = []
    for run_dir in sorted(args.output_dir.glob("task3_audit_*/artifacts")):
        for path in sorted(run_dir.glob("*.pt")):
            checksums.append(f"{sha256_of(path)}  {path.relative_to(args.output_dir)}")
    checksums.append(f"{sha256_of(weights)}  {weights.relative_to(args.output_dir)}")
    (export_dir / "checksums.sha256").write_text("\n".join(checksums) + "\n", encoding="utf-8")
    write_data_split(args.preprocessed_dir, export_dir / "data-split.md", args.raw_dir)
    manifest = args.preprocessed_dir / "manifest.json"
    if manifest.is_file():
        (export_dir / "preprocess_manifest.json").write_bytes(manifest.read_bytes())
    for config in (STAGE1, STAGE2):
        (export_dir / config.name).write_bytes(config.read_bytes())
    if mirror is not None:
        from audit_mirror import mirror_tree

        mirror_tree(export_dir, mirror / "export")
    print(f"export: {len(checksums)} checksums, configs, data-split.md -> {export_dir}", flush=True)


def stage_predict(args: argparse.Namespace, final: Path) -> None:
    if args.raw_dir is None:
        raise SystemExit("--raw-dir (with validating_prospective/) is required for predict")
    out_dir = args.output_dir / "submission_reproduced"
    if (out_dir / "task3.zip").is_file():
        print(f"predict: exists ({out_dir / 'task3.zip'})", flush=True)
        return
    cmd = [sys.executable, "-u", str(ROOT / "scripts" / "make_task3_submission.py"),
           "--checkpoint", str(final), "--architecture", "conditional", "--tta",
           "--data-dir", str(args.raw_dir), "--out-dir", str(out_dir),
           "--device", args.device, "--batch-size", "8"]
    print("predict:", " ".join(cmd), flush=True)
    # Streamed through print so the child's output lands in the console log as well.
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as child:
        for line in child.stdout:
            print(line, end="", flush=True)
    if child.returncode:
        raise SystemExit(f"predict failed with exit code {child.returncode}")


# ---------------------------------------------------------------------------- main
def main() -> None:
    args = parse_args()
    # The audit tools opened ./audit-logs relative to the launch directory when line 2 ran,
    # and the training logger will do the same lazily; both must land in the same place.
    if Path.cwd().resolve() != PIPELINE:
        raise SystemExit(f"run this from inside {PIPELINE} (cwd is {Path.cwd()})")
    console_dir = PIPELINE / "console-logs"
    console_dir.mkdir(exist_ok=True)
    console = (console_dir / f"{stamp()}_{'-'.join(args.stages)}.txt").open("a", encoding="utf-8")
    sys.stdout = Tee(sys.stdout, console)
    sys.stderr = Tee(sys.stderr, console)

    mirror = args.mirror_dir
    pairs = []
    if mirror is not None:
        mirror.mkdir(parents=True, exist_ok=True)
        pairs = [(PIPELINE / "audit-logs", mirror / "audit-logs"), (console_dir, mirror / "console-logs")]
        if not str(args.output_dir.resolve()).startswith(str(mirror.resolve())):
            pairs.append((args.output_dir, mirror / "runs"))
        from audit_mirror import mirror_all, start_thread

        start_thread(pairs, args.mirror_interval)

    import torch

    micro = args.micro_batch or auto_micro_batch(args.device)
    if EFFECTIVE_BATCH % micro:
        raise SystemExit(f"--micro-batch must divide {EFFECTIVE_BATCH}")
    workers = args.workers or max(1, min(8, (os.cpu_count() or 2)))
    preprocess_workers = args.preprocess_workers or max(1, min(8, (os.cpu_count() or 2)))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    record_environment(args, mirror, micro, workers)
    print(f"stages: {args.stages}", flush=True)
    # One line per launch ("segment"): the audit tools name their files <log>_<pid>_<time>,
    # so the pid here is what ties a log file to the stage and command that produced it.
    segment = {"started": _dt.datetime.now().isoformat(), "pid": os.getpid(), "stages": args.stages,
               "argv": sys.argv[1:], "micro_batch": micro, "accumulation": EFFECTIVE_BATCH // micro,
               "workers": workers, "smoke": args.smoke, "console_log": console.name}
    for directory in filter(None, (mirror, console_dir)):
        with (directory / "segments.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(segment) + "\n")

    smoke_data = {"data.params.require_complete": False, "data.params.validation_samples": 64,
                  "data.params.field_strengths": list(SMOKE_FIELDS)}
    smoke_stage1 = {"training.params.pretrain_steps": 20, "training.params.pretrain_save_every": 10,
                    "training.params.pretrain_val_every": 10, "training.params.epochs": 2,
                    "data.params.pretrain_validation_samples": 64, **smoke_data} if args.smoke else {}
    smoke_stage2 = {"training.params.epochs": 2, **smoke_data} if args.smoke else {}
    average_epochs = [1, 2] if args.smoke else [int(e) for e in args.average_epochs.split(",")]

    started = time.time()
    stage1_final = stage2_artifacts = final = None
    try:
        if "preprocess" in args.stages:
            stage_preprocess(args, preprocess_workers)
        if "stage1" in args.stages:
            stage1_final = stage_train(STAGE1, args, micro, workers, smoke_stage1)
        widened = None
        if "widen" in args.stages:
            if stage1_final is None:
                epochs = smoke_stage1.get("training.params.epochs", 25)
                stage1_final = args.output_dir / STAGE1.stem / "artifacts" / f"task3_unet_finetune_{epochs}.pt"
            widened = stage_widen(args, stage1_final)
        if "stage2" in args.stages:
            if widened is None:
                widened = next((args.output_dir / STAGE1.stem / "artifacts").glob("widened4_from_e*.pt"))
            stage_train(STAGE2, args, micro, workers,
                        {"model.params.checkpoint": str(widened), **smoke_stage2})
        stage2_artifacts = args.output_dir / STAGE2.stem / "artifacts"
        if "average" in args.stages:
            final = stage_average(args, stage2_artifacts, average_epochs)
        if final is None:
            final = stage2_artifacts / f"avg_e{average_epochs[0]}_e{average_epochs[-1]}.pt"
        if "export" in args.stages:
            stage_export(args, final, mirror)
        if "predict" in args.stages:
            stage_predict(args, final)
        print(f"all requested stages done in {(time.time() - started) / 3600:.2f} h", flush=True)
    finally:
        if pairs:
            mirror_all(pairs)
        console.flush()


if __name__ == "__main__":
    main()
