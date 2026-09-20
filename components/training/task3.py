from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from tqdm import tqdm

from eval_pipeline.components.trainers.base import Trainer
from eval_pipeline.context import TrainingContext
from eval_pipeline.registry import register_component
from mrixfields.audit import AUDIT_ENABLED, get_mem_usage, get_train_logger

#: Audit logger, per the Data Integrity Policy (wiki 642237, Rule I.3/4/5). Built on first
#: use rather than at import: this module is listed in every config's registry.paths, so
#: scripts/eval_holdout.py imports it too, and an eval run has no business opening a
#: training log.
_LOGGER = None


def audit_logger():
    global _LOGGER
    if _LOGGER is None:
        # console=False: the file is the record. The tools' default also echoes every
        # line to stderr, which for ~200k micro-batch lines makes a notebook output cell
        # unusable; the per-epoch summaries below still go to the console log.
        _LOGGER = get_train_logger(console=False)
    return _LOGGER


def loss_weights(losses: dict[str, Any]) -> dict[str, float]:
    """The configured weight of each loss, for the audit log's optional LossWeight field."""
    return {name: float(item.get("weight", 1.0)) for name, item in losses.items()}


def block_mask(
    images: torch.Tensor, ratio: float, patch_size: int, generator: torch.Generator | None = None
) -> torch.Tensor:
    if not 0.0 < ratio < 1.0:
        raise ValueError("mask_ratio must be between 0 and 1")
    if patch_size < 1:
        raise ValueError("mask_patch_size must be positive")
    height, width = images.shape[-2:]
    grid = torch.rand(
        images.size(0),
        1,
        (height + patch_size - 1) // patch_size,
        (width + patch_size - 1) // patch_size,
        device=images.device,
        generator=generator,
    ) < ratio
    return grid.repeat_interleave(patch_size, 2).repeat_interleave(patch_size, 3)[..., :height, :width]


def masked_l1(prediction: torch.Tensor, images: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """L1 on the masked-out patches, restricted to non-air voxels where any exist."""
    selected = mask.expand_as(images) & (images > -0.99)
    if not selected.any():
        selected = mask.expand_as(images)
    return (prediction - images).abs()[selected].mean()


def weighted_reconstruction_loss(
    losses: dict[str, Any], prediction: torch.Tensor, target: torch.Tensor
) -> tuple[torch.Tensor, dict[str, float]]:
    if not losses:
        raise ValueError("Task 3 training requires at least one configured loss")
    total = prediction.new_zeros(())
    values = {}
    for name, item in losses.items():
        loss = item["loss_fn"](prediction, target)
        total = total + float(item.get("weight", 1.0)) * loss
        values[name] = float(loss.detach())
    return total, values


def ssim_uniform7(prediction: torch.Tensor, target: torch.Tensor) -> float:
    """SSIM as the challenge scorer computes it (skimage defaults: 7x7 uniform window,
    unbiased covariance, border dropped, data_range 1 on [0, 1]). The same arithmetic as
    components/losses/reconstruction.py::SSIMLoss, kept here so the validation metric is
    reported whether or not that loss is configured."""
    x = prediction.float().add(1).div(2)
    y = target.float().add(1).div(2)
    window, points = 7, 49
    cov_norm = points / (points - 1)
    mu_x = F.avg_pool2d(x, window, stride=1)
    mu_y = F.avg_pool2d(y, window, stride=1)
    vx = cov_norm * (F.avg_pool2d(x * x, window, stride=1) - mu_x * mu_x)
    vy = cov_norm * (F.avg_pool2d(y * y, window, stride=1) - mu_y * mu_y)
    vxy = cov_norm * (F.avg_pool2d(x * y, window, stride=1) - mu_x * mu_y)
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    ssim = (((2 * mu_x * mu_y + c1) * (2 * vxy + c2))
            / ((mu_x ** 2 + mu_y ** 2 + c1) * (vx + vy + c2)))
    return float(ssim.mean())


#: Joint domains are ``modality_index * len(FIELDS) + field_index`` with FIELDS ordered
#: ("0.1T", "1.5T", "3T", "5T", "7T"), so the lowest field is field index 0 in every modality.
FIELDS_PER_MODALITY = 5
LOW_FIELD_INDEX = 0


def low_field_mask(
    source_domain: torch.Tensor, target_domain: torch.Tensor, ends: str
) -> torch.Tensor:
    """Samples with 0.1T at the requested end(s) of the transition.

    0.1T touches 40% of transitions but carries 50% of the error, so weighting these up
    makes the training objective proportional to where the error actually is. ``ends``
    picks which asymmetry to target: mapping *from* 0.1T is information recovery, mapping
    *to* it is information destruction, and the two score differently.
    """
    src_low = source_domain % FIELDS_PER_MODALITY == LOW_FIELD_INDEX
    tgt_low = target_domain % FIELDS_PER_MODALITY == LOW_FIELD_INDEX
    if ends == "source":
        return src_low
    if ends == "target":
        return tgt_low
    if ends == "either":
        return src_low | tgt_low
    raise ValueError(f"low_field_ends must be source, target or either, got {ends!r}")


@register_component("task3_unet_trainer", category="training")
class Task3UNetTrainer(Trainer[dict[str, Any], torch.nn.Module, dict[str, Any]]):
    """Masked-image pretraining followed by supervised fine-tuning of the conditional U-Net.

    Two additions over the run that produced the submitted checkpoints, both exact no-ops
    at their defaults:

    ``accumulation_steps`` (default 1). The loader yields micro-batches of
    ``data.params.batch_size`` and the optimizer steps once per ``accumulation_steps`` of
    them, each loss scaled by 1/k. The network is InstanceNorm throughout, so no statistic
    depends on how a batch is composed, and every configured loss is a per-sample mean over
    equal-sized micro-batches -- the accumulated gradient is the batch-64 gradient up to
    float rounding. This is what lets a 16 GB GPU reproduce the batch-64 runs.

    ``resume_from``. A checkpoint written by ``_save`` carries the model, the optimizer,
    the phase and the step or epoch it was written at, so a run that dies (a Colab session
    ends, a data race) is continued from that point rather than restarted. Both phases are
    resumable; a fine-tune checkpoint implies the pretraining it followed is complete.

    The audit log receives one line per micro-batch (Rule I.3), one ``[Validation]`` line
    per epoch and per pretraining validation interval (I.4) and one ``[Checkpoint]`` line
    per saved checkpoint (I.5).
    """

    def train(
        self,
        *,
        data: dict[str, Any],
        model: torch.nn.Module,
        losses: dict[str, Any],
        metrics: dict[str, Any],
        context: TrainingContext,
    ) -> dict[str, Any]:
        del metrics
        device = self._device()
        model = model.to(device)
        result: dict[str, Any] = {"device": str(device)}
        print(f"Audit logging: {'enabled' if AUDIT_ENABLED else 'DISABLED'}", flush=True)

        resume = None
        resume_from = self.params.get("resume_from")
        if resume_from:
            resume = torch.load(resume_from, map_location=device, weights_only=False)
            if not isinstance(resume, dict) or "model" not in resume or "phase" not in resume:
                raise ValueError(f"{resume_from} is not a checkpoint written by this trainer")
            model.load_state_dict(resume["model"])
            print(f"Resuming from {resume_from}: phase={resume['phase']} "
                  f"progress={resume['progress']}", flush=True)
            result["resumed_from"] = str(resume_from)

        pretrain_steps = int(self.params.get("pretrain_steps", 0))
        if pretrain_steps:
            if resume is not None and resume["phase"] == "finetune":
                print("Pretraining already complete in an earlier segment; skipping.", flush=True)
                result["pretrain"] = {"steps": pretrain_steps, "skipped": True}
            else:
                if "pretrain" not in data:
                    raise ValueError("pretrain_steps > 0 requires data.params.include_retro=true")
                result["pretrain"] = self._pretrain(
                    model, data["pretrain"], device, pretrain_steps, context,
                    data.get("pretrain_validation"),
                    resume if resume is not None and resume["phase"] == "pretrain" else None,
                )
            # The retrospective loader's persistent workers would otherwise sit on their
            # memory for the whole fine-tune; dropping the last reference shuts them down.
            data.pop("pretrain", None)
            data.pop("pretrain_validation", None)
            import gc

            gc.collect()

        result["finetune"] = self._finetune(
            model, data["train"], losses, device, context, data.get("validation"),
            resume if resume is not None and resume["phase"] == "finetune" else None,
        )
        context.state["model"] = model
        return result

    # ------------------------------------------------------------------ pretraining
    def _pretrain(
        self,
        model: torch.nn.Module,
        loader: Any,
        device: torch.device,
        steps: int,
        context: TrainingContext,
        validation_loader: Any = None,
        resume: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=float(self.params.get("pretrain_learning_rate", 1e-4)),
            betas=(
                float(self.params.get("pretrain_beta1", 0.0)),
                float(self.params.get("pretrain_beta2", 0.99)),
            ),
            weight_decay=float(self.params.get("pretrain_weight_decay", 1e-4)),
        )
        ratio = float(self.params.get("mask_ratio", 0.5))
        patch_size = int(self.params.get("mask_patch_size", 16))
        save_every = int(self.params.get("pretrain_save_every", 10000))
        val_every = int(self.params.get("pretrain_val_every", 0))
        log_checkpoints = bool(self.params.get("log_checkpoints", True))
        print_every = max(1, int(self.params.get("pretrain_print_every", 1000)))
        accumulation = max(1, int(self.params.get("accumulation_steps", 1)))
        step = 0
        last_loss = 0.0
        use_amp = bool(self.params.get("amp", True)) and device.type == "cuda"
        scaler = torch.amp.GradScaler(device.type, enabled=use_amp)
        if resume is not None:
            optimizer.load_state_dict(resume["optimizer"])
            step = int(resume["progress"])
            if "scaler" in resume:
                scaler.load_state_dict(resume["scaler"])
        model.train()
        print(f"Pretraining: {steps} steps (from {step}), accumulation x{accumulation}", flush=True)

        validation: dict[str, Any] | None = None
        best_validation = float("inf")

        def validate() -> dict[str, Any] | None:
            nonlocal validation, best_validation
            if validation_loader is None:
                return None
            validation = self._validate_pretrain(model, validation_loader, device, ratio,
                                                 patch_size, use_amp)
            is_best = validation["masked_l1"] < best_validation
            best_validation = min(best_validation, validation["masked_l1"])
            audit_logger().info(
                f"[Validation] Epoch:0, Iteration:{step}, ValTotalLoss:{validation['masked_l1']:.6f}, "
                f"ValLosses:{{'masked_l1': {validation['masked_l1']:.6f}}}, "
                f"ValMetrics:{validation['metrics']}, Stage:pretraining"
            )
            context.tracker.log_loss("validation_masked_l1", validation["masked_l1"], step=step,
                                     stage="pretraining")
            print(f"Pretraining validation [{step}/{steps}] masked_l1={validation['masked_l1']:.6f} "
                  f"{validation['metrics']}", flush=True)
            model.train()
            validation["is_best"] = is_best
            return validation

        def save() -> Path:
            path = self._save(model, optimizer, context.paths.artifacts_dir, "pretrain", step, scaler)
            self._log_checkpoint(path, 0, validation, step=step, stage="pretraining")
            if log_checkpoints:
                context.tracker.log_artifact(path, artifact_path="checkpoints")
            return path

        micro = 0
        last_validated = -1
        optimizer.zero_grad(set_to_none=True)
        while step < steps:
            for batch in loader:
                images = batch["image"].to(device)
                domains = batch["domain"].to(device).long()
                mask = block_mask(images, ratio, patch_size)
                with torch.amp.autocast(device.type, enabled=use_amp):
                    prediction = model(images.masked_fill(mask, 0.0), domains)
                    loss = masked_l1(prediction, images, mask)

                scaler.scale(loss / accumulation).backward()
                micro += 1
                last_loss = float(loss.detach())
                stepped = micro % accumulation == 0
                if stepped:
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                    step += 1

                audit_logger().info(
                    f"Epoch:0, Iteration:{step if stepped else step + 1}, "
                    f"MicroStep:{(micro - 1) % accumulation + 1}/{accumulation}, "
                    f"LR:{optimizer.param_groups[0]['lr']}, Scheduler:None, "
                    f"BatchSize:{images.shape[0]}, EffectiveBatchSize:{images.shape[0] * accumulation}, "
                    f"Loss:{last_loss:.6f}, Losses:{{'masked_l1': {last_loss:.6f}}}, "
                    f"LossWeight:{{'masked_l1': 1.0}}, MemUsage:{get_mem_usage()}, "
                    f"Stage:pretraining"
                )
                if not stepped:
                    continue

                if step % print_every == 0 or step == steps:
                    context.tracker.log_loss("masked_l1", last_loss, step=step, stage="pretraining")
                    print(f"Pretraining [{step}/{steps}] masked_l1={last_loss:.6f}", flush=True)
                if val_every > 0 and step % val_every == 0 and step != steps:
                    validate()
                    last_validated = step
                if save_every > 0 and step % save_every == 0 and step != steps:
                    # A checkpoint line reports the validation of the weights it saves,
                    # never a stale one from an earlier interval.
                    if last_validated != step:
                        validate()
                        last_validated = step
                    save()
                if step >= steps:
                    break

        if last_validated != step:
            validate()
        checkpoint = save()
        return {"steps": step, "loss": last_loss, "checkpoint": str(checkpoint),
                "validation": validation}

    def _validate_pretrain(self, model, loader, device, ratio, patch_size, use_amp) -> dict[str, Any]:
        """Masked-L1 on a fixed set of slices with a fixed mask, so the curve is comparable
        across intervals and across runs: only the weights change between two calls."""
        model.eval()
        generator = torch.Generator(device=device).manual_seed(int(self.params.get("validation_seed", 1234)))
        total, ssim_total, seen = 0.0, 0.0, 0
        with torch.no_grad():
            for batch in loader:
                images = batch["image"].to(device)
                domains = batch["domain"].to(device).long()
                mask = block_mask(images, ratio, patch_size, generator=generator)
                with torch.amp.autocast(device.type, enabled=use_amp):
                    prediction = model(images.masked_fill(mask, 0.0), domains)
                    loss = masked_l1(prediction, images, mask)
                total += float(loss.detach())
                ssim_total += ssim_uniform7(prediction.float().clamp(-1, 1), images)
                seen += 1
        value = total / max(seen, 1)
        return {"masked_l1": value,
                "metrics": {"inpainted_ssim": round(ssim_total / max(seen, 1), 6), "batches": seen}}

    # ------------------------------------------------------------------ fine-tuning
    def _finetune(
        self,
        model: torch.nn.Module,
        loader: Any,
        losses: dict[str, Any],
        device: torch.device,
        context: TrainingContext,
        validation_loader: Any = None,
        resume: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        epochs = int(self.params.get("epochs", 50))
        if epochs < 1:
            raise ValueError("epochs must be positive")
        save_every = int(self.params.get("save_every", 10))
        # log_artifact copies each checkpoint into mlruns/, so a tracked run costs
        # twice its checkpoints on disk. The copy is byte-identical to the one in
        # runs/<name>/artifacts/ and only feeds the MLflow artifact browser, so it
        # is the first thing to drop when space is tight. Default stays True so
        # existing configs are unaffected.
        log_checkpoints = bool(self.params.get("log_checkpoints", True))
        learning_rate = float(self.params.get("learning_rate", 5e-5))
        encoder_scale = float(self.params.get("encoder_lr_scale", 1.0))
        accumulation = max(1, int(self.params.get("accumulation_steps", 1)))
        # A model carrying a pretrained backbone can expose its own parameter
        # groups so the encoder steps slower than the freshly initialised
        # decoder. Anything else keeps the original single-group optimizer.
        if encoder_scale != 1.0 and hasattr(model, "optimizer_param_groups"):
            parameters = model.optimizer_param_groups(learning_rate, encoder_scale)
            print(f"Discriminative lr: decoder={learning_rate:g} encoder={learning_rate * encoder_scale:g}", flush=True)
        else:
            parameters = model.parameters()
        optimizer = torch.optim.Adam(
            parameters,
            lr=learning_rate,
            betas=(float(self.params.get("beta1", 0.5)), float(self.params.get("beta2", 0.999))),
            weight_decay=float(self.params.get("weight_decay", 0.0)),
        )
        last_loss = 0.0
        checkpoint: Path | None = None
        use_amp = bool(self.params.get("amp", True)) and device.type == "cuda"
        scaler = torch.amp.GradScaler(device.type, enabled=use_amp)
        # 0.1T carries 50% of the Task 3 error on 40% of the transitions. Weight 0 is an
        # exact no-op, so every config predating this keeps its trajectory bit-identical.
        low_field_weight = float(self.params.get("low_field_weight", 0.0))
        low_field_ends = str(self.params.get("low_field_ends", "either"))
        if low_field_weight > 0.0:
            low_field_mask(torch.zeros(1, dtype=torch.long),
                           torch.zeros(1, dtype=torch.long), low_field_ends)  # validate early
        start_epoch = 1
        if resume is not None:
            optimizer.load_state_dict(resume["optimizer"])
            if "scaler" in resume:
                scaler.load_state_dict(resume["scaler"])
            start_epoch = int(resume["progress"]) + 1
        print(f"Fine-tuning: {epochs} epochs (from {start_epoch}), accumulation x{accumulation}",
              flush=True)
        if low_field_weight > 0.0:
            print(f"0.1T loss weight: +{low_field_weight:g} on '{low_field_ends}' end(s)",
                  flush=True)
        show_progress = bool(self.params.get("progress", True))
        progress_interval = float(self.params.get("progress_interval", 5.0))

        # Early stopping. patience <= 0 disables it entirely, preserving the
        # original behaviour of running every epoch.
        patience = int(self.params.get("early_stopping_patience", 0))
        min_delta = float(self.params.get("early_stopping_min_delta", 0.0))
        restore_best = bool(self.params.get("early_stopping_restore_best", True))
        best_train = float("inf")
        train_wait = 0
        best_epoch = 0
        best_state: dict[str, torch.Tensor] | None = None
        stopped_early = False
        stop_reason = None
        if patience > 0:
            configured = str(self.params.get("early_stopping_monitor", "validation"))
            monitor = configured if validation_loader is not None else "train"
            note = "" if validation_loader is not None else "  (no validation loader)"
            print(
                f"Early stopping: monitor={monitor} patience={patience} "
                f"min_delta={min_delta:g} restore_best={restore_best}{note}",
                flush=True,
            )

        # Global optimizer-step counter for the audit log's Iteration field: it runs across
        # epochs rather than resetting, so (Epoch, Iteration) is unique over the whole run.
        # On resume it continues from where the interrupted segment's counter would be.
        steps_per_epoch = -(-len(loader) // accumulation)
        iteration = (start_epoch - 1) * steps_per_epoch
        validation: dict[str, Any] | None = None
        best_validation = float("inf")

        if start_epoch > epochs:
            # Nothing left to train: the last checkpoint already is the final one.
            checkpoint = Path(self.params["resume_from"])
            print(f"All {epochs} epochs already complete: {checkpoint}", flush=True)
            return {"epochs": epochs, "loss": float("nan"), "checkpoint": str(checkpoint),
                    "skipped": True}

        completed_epochs = start_epoch - 1
        for epoch in range(start_epoch, epochs + 1):
            model.train()
            running_loss = 0.0
            running_values = {name: 0.0 for name in losses}
            batches = 0
            micro = 0
            optimizer.zero_grad(set_to_none=True)
            progress = tqdm(
                loader,
                desc=f"Epoch {epoch}/{epochs}",
                unit="batch",
                mininterval=progress_interval,
                disable=not show_progress,
            )
            for batch in progress:
                source = batch["source"].to(device)
                target = batch["target"].to(device)
                source_domain = batch["source_domain"].to(device).long()
                target_domain = batch["target_domain"].to(device).long()
                # 39: absent unless the data module emits it, and the model ignores None,
                # so a config without slice conditioning is unchanged.
                slice_pos = batch.get("slice_pos")
                if slice_pos is not None:
                    slice_pos = slice_pos.to(device)
                with torch.amp.autocast(device.type, enabled=use_amp):
                    prediction = model(source, target_domain, source_domain, slice_pos)
                    loss, values = weighted_reconstruction_loss(losses, prediction, target)
                    if low_field_weight > 0.0:
                        # Re-charge the same losses on the 0.1T subset of the batch and add
                        # them on top, so a 0.1T sample contributes (1 + low_field_weight)
                        # times what it otherwise would. Done by re-running the configured
                        # losses on a slice rather than by making them per-sample, so every
                        # loss implementation stays untouched and weight 0 is a no-op.
                        selected = low_field_mask(source_domain, target_domain, low_field_ends)
                        if bool(selected.any()):
                            extra, _ = weighted_reconstruction_loss(
                                losses, prediction[selected], target[selected]
                            )
                            loss = loss + low_field_weight * extra

                scaler.scale(loss / accumulation).backward()
                micro += 1
                # The last micro-batch of an epoch steps even if the group is short: with a
                # drop_last=False loader the final group is whatever remains, exactly as a
                # batch-64 loader's final batch is whatever remains.
                stepped = micro % accumulation == 0 or micro == len(loader)
                if stepped:
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                    iteration += 1
                running_loss += float(loss.detach())
                progress.set_postfix(loss=f"{float(loss.detach()):.4f}", refresh=False)
                for name, value in values.items():
                    running_values[name] += value
                batches += 1

                audit_logger().info(
                    f"Epoch:{epoch}, Iteration:{iteration if stepped else iteration + 1}, "
                    f"MicroStep:{(micro - 1) % accumulation + 1}/{accumulation}, "
                    f"LR:{optimizer.param_groups[0]['lr']}, Scheduler:None, "
                    f"BatchSize:{source.shape[0]}, EffectiveBatchSize:{source.shape[0] * accumulation}, "
                    f"Loss:{float(loss.detach()):.6f}, "
                    f"Losses:{ {k: round(v, 6) for k, v in values.items()} }, "
                    f"LossWeight:{loss_weights(losses)}, MemUsage:{get_mem_usage()}, "
                    f"Stage:finetuning"
                )

            last_loss = running_loss / max(batches, 1)
            context.tracker.log_loss("total", last_loss, step=epoch, stage="finetuning")
            for name, value in running_values.items():
                context.tracker.log_loss(name, value / max(batches, 1), step=epoch, stage="finetuning")
            print(f"Fine-tuning [{epoch}/{epochs}] total={last_loss:.6f}", flush=True)

            # A held-out subject is the only signal that can actually see
            # overfitting; training loss falls right through it.
            monitored = last_loss
            validation = None
            if validation_loader is not None:
                validation = self._validate_finetune(model, validation_loader, losses, device, use_amp)
                validation_loss = validation["total"]
                validation["is_best"] = validation_loss < best_validation
                best_validation = min(best_validation, validation_loss)
                context.tracker.log_loss("validation", validation_loss, step=epoch, stage="finetuning")
                for name, value in validation["losses"].items():
                    context.tracker.log_loss(f"validation_{name}", value, step=epoch, stage="finetuning")
                context.tracker.log_metric("validation_ssim", validation["metrics"]["ssim"],
                                           step=epoch, stage="finetuning")
                audit_logger().info(
                    f"[Validation] Epoch:{epoch}, ValTotalLoss:{validation_loss:.6f}, "
                    f"ValLosses:{validation['losses']}, ValMetrics:{validation['metrics']}, "
                    f"TrainTotalLoss:{last_loss:.6f}, "
                    f"TrainLosses:{ {k: round(v / max(batches, 1), 6) for k, v in running_values.items()} }, "
                    f"Stage:finetuning"
                )
                print(f"Validation [{epoch}/{epochs}] total={validation_loss:.6f} "
                      f"{validation['losses']} {validation['metrics']}", flush=True)
                if str(self.params.get("early_stopping_monitor", "validation")) == "validation":
                    monitored = validation_loss
            else:
                audit_logger().info(
                    f"[Validation] Epoch:{epoch}, ValTotalLoss:nan, ValLosses:{{}}, ValMetrics:{{}}, "
                    f"TrainTotalLoss:{last_loss:.6f}, Note:'no validation loader configured', "
                    f"Stage:finetuning"
                )

            if patience > 0:
                # best/best_epoch/best_state must move together, so the
                # restored weights are the ones the reported loss belongs to.
                if monitored < best_train - min_delta:
                    best_train = monitored
                    best_epoch = epoch
                    if restore_best:
                        best_state = {
                            key: value.detach().cpu().clone()
                            for key, value in model.state_dict().items()
                        }
                    train_wait = 0
                else:
                    train_wait += 1

                # With a holdout_subjects loader this watches validation loss and
                # so does stop on overfitting; without one it falls back to the
                # training loss and stops only on convergence. Name whichever it
                # actually watched -- a run that reports the wrong one cannot be
                # told apart from a run that had no held-out signal at all.
                if train_wait >= patience:
                    stop_reason = f"{monitor} loss flat for {patience} epochs"
                    stopped_early = True
                    print(
                        f"Early stopping at epoch {epoch}/{epochs}: {stop_reason}. "
                        f"Best epoch {best_epoch}.",
                        flush=True,
                    )

            if save_every > 0 and epoch % save_every == 0 and not (epoch == epochs and not stopped_early):
                checkpoint = self._save(model, optimizer, context.paths.artifacts_dir, "finetune", epoch, scaler)
                self._log_checkpoint(checkpoint, epoch, validation, stage="finetuning")
                if log_checkpoints:
                    context.tracker.log_artifact(checkpoint, artifact_path="checkpoints")

            if stopped_early:
                completed_epochs = epoch
                break
        else:
            completed_epochs = epochs

        if restore_best and best_state is not None and best_epoch != completed_epochs:
            model.load_state_dict(best_state)
            print(f"Restored best weights from epoch {best_epoch}.", flush=True)

        checkpoint = self._save(
            model, optimizer, context.paths.artifacts_dir, "finetune", completed_epochs, scaler
        )
        self._log_checkpoint(checkpoint, completed_epochs, validation, stage="finetuning", final=True)
        if log_checkpoints:
            context.tracker.log_artifact(checkpoint, artifact_path="checkpoints")
        summary: dict[str, Any] = {
            "epochs": completed_epochs,
            "loss": last_loss,
            "checkpoint": str(checkpoint),
        }
        if validation is not None:
            summary["validation"] = validation
        if patience > 0:
            summary["stopped_early"] = stopped_early
            summary["best_epoch"] = best_epoch
            if stop_reason:
                summary["stop_reason"] = stop_reason
            if best_train != float("inf"):
                summary[f"best_{monitor}_loss"] = best_train
        return summary

    def _validate_finetune(self, model, loader, losses, device, use_amp) -> dict[str, Any]:
        model.eval()
        total, seen = 0.0, 0
        per_loss = {name: 0.0 for name in losses}
        ssim_total = 0.0
        with torch.no_grad():
            for batch in loader:
                target = batch["target"].to(device)
                with torch.amp.autocast(device.type, enabled=use_amp):
                    slice_pos = batch.get("slice_pos")
                    if slice_pos is not None:
                        slice_pos = slice_pos.to(device)
                    prediction = model(
                        batch["source"].to(device),
                        batch["target_domain"].to(device).long(),
                        batch["source_domain"].to(device).long(),
                        slice_pos,
                    )
                    loss, values = weighted_reconstruction_loss(losses, prediction, target)
                total += float(loss.detach())
                for name, value in values.items():
                    per_loss[name] += value
                # Eval-mode forward already clamps to [-1, 1], as inference does.
                ssim_total += ssim_uniform7(prediction, target)
                seen += 1
        n = max(seen, 1)
        return {
            "total": total / n,
            "losses": {name: round(value / n, 6) for name, value in per_loss.items()},
            "metrics": {"ssim": round(ssim_total / n, 6), "batches": seen},
        }

    # ------------------------------------------------------------------ plumbing
    def _log_checkpoint(self, path: Path, epoch: int, validation: dict[str, Any] | None,
                        *, stage: str, step: int | None = None, final: bool = False) -> None:
        loss = validation.get("total", validation.get("masked_l1")) if validation else float("nan")
        metrics = dict(validation.get("metrics", {})) if validation else {}
        if step is not None:
            metrics["iteration"] = step
        if final:
            metrics["final"] = True
        audit_logger().info(
            f"[Checkpoint] Saved to: {path} | Epoch:{epoch}, "
            f"IsBest:{bool(validation and validation.get('is_best'))}, "
            f"ValLoss:{loss:.6f}, ValMetrics:{metrics}, Stage:{stage}"
        )

    def _device(self) -> torch.device:
        configured = self.params.get("device")
        if isinstance(configured, list):
            configured = configured[0]
            if isinstance(configured, int):
                configured = f"cuda:{configured}"
        device = torch.device(configured or ("cuda" if torch.cuda.is_available() else "cpu"))
        return torch.device("cpu") if device.type == "cuda" and not torch.cuda.is_available() else device

    @staticmethod
    def _save(
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        directory: Path,
        phase: str,
        progress: int,
        scaler: torch.amp.GradScaler | None = None,
    ) -> Path:
        path = directory / f"task3_unet_{phase}_{progress}.pt"
        payload = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "phase": phase,
            "progress": progress,
        }
        if scaler is not None:
            payload["scaler"] = scaler.state_dict()
        torch.save(payload, path)
        return path
