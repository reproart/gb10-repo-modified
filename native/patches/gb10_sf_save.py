"""SpecForge checkpoints without a second copy of the optimizer state (unified memory).

SpecForge (daeb05c5) builds a checkpoint's optimizer state with
`local_tensor(value).detach().cpu().clone()` for every moment and
`local_tensor(param.detach()).cpu().clone()` for every FP32 master weight
(training/backend.py, TrainingBackend._torch_optimizer_state_dict), then
torch.save()s it. On a discrete GPU that is a host copy; on a GB10, where CPU
and GPU share the 128 GB, it is a second copy in the same memory: for Muse's
2.77B draft the masters and the two Adam moments are ~33 GB, taken all at once
next to the capture server, the Mooncake segment and the trainer itself. The
first Muse smoke run was killed so at its first save (oom-kill of the trainer,
24.6 GB of such copies resident).

The copy buys nothing here: the save is synchronous (nothing trains between
building the state and writing it) and torch.save moves a CUDA tensor's storage
to the host one storage at a time while it writes. So this patch returns the
detached tensors themselves (no .cpu().clone()); the file is the same (a
checkpoint saved from CUDA tensors loads with SpecForge's map_location="cpu"
for export, onto the GPU for resume), the peak is one tensor instead of all.

Second, around every checkpoint (TrainerController.save_checkpoint) the CUDA
caching allocator's free blocks go back to the system (gc, empty_cache): they
grow with the longest sequences a run has seen, and on a GB10 they are host
memory the save's gathers need. The full run's end-of-run save, after three
steps, left 0.2 GiB available where the one-step smoke run's left 10.5 GiB.

The method is rebuilt from the installed SpecForge's own source with only those
two expressions changed; if either is missing (another SpecForge), it logs a
warning and leaves the method alone. Enabled by GB10_SF_SAVE=1
(../train/dflash2/specforge/sf-muse.sh sets it for the trainer).
SpecForge is MIT-licensed (sgl-project); nothing of it is copied here.
"""

from __future__ import annotations

import functools
import gc
import inspect
import logging
import textwrap

logger = logging.getLogger("gb10_sf_save")

TARGET_MODULE = "specforge.training.backend"
CONTROLLER_MODULE = "specforge.training.controller"
CONTROLLER_CLASS = "TrainerController"
METHOD = "_torch_optimizer_state_dict"
REPLACE = (
    ("local_tensor(value).detach().cpu().clone()", "local_tensor(value).detach()"),
    ("local_tensor(param.detach()).cpu().clone()", "local_tensor(param.detach())"),
)


def rewrite(source: str) -> str | None:
    """The method's source without the host copies, or None when it is not the expected code."""
    out = textwrap.dedent(source)
    for old, new in REPLACE:
        if out.count(old) != 1:
            return None
        out = out.replace(old, new)
    return out


def apply(mod) -> None:
    owners = [c for c in vars(mod).values()
              if isinstance(c, type) and c.__module__ == mod.__name__ and METHOD in vars(c)]
    if len(owners) != 1:
        logger.warning("gb10_sf_save: %s.%s defined by %d classes, expected 1; not patched",
                       mod.__name__, METHOD, len(owners))
        return
    cls = owners[0]
    fn = vars(cls)[METHOD]
    if getattr(fn, "_gb10_sf_save", False):
        return
    try:
        new_source = rewrite(inspect.getsource(fn))
    except (OSError, TypeError):
        new_source = None
    if new_source is None:
        logger.warning("gb10_sf_save: %s.%s is not the code this patch knows; not patched",
                       cls.__name__, METHOD)
        return
    namespace: dict = {}
    exec(compile(new_source, f"<gb10_sf_save: {mod.__file__}>", "exec"), vars(mod), namespace)  # noqa: S102
    patched = namespace[METHOD]
    patched._gb10_sf_save = True
    patched.__wrapped__ = fn
    setattr(cls, METHOD, patched)
    logger.warning("gb10_sf_save: %s.%s saves the optimizer state without a host copy",
                   cls.__name__, METHOD)


def release_cached() -> float:
    """Collect garbage and hand the CUDA allocator's free blocks back; GiB released."""
    gc.collect()
    try:
        import torch
    except ImportError:
        return 0.0
    if not torch.cuda.is_available():
        return 0.0
    before = torch.cuda.memory_reserved()
    torch.cuda.empty_cache()
    return (before - torch.cuda.memory_reserved()) / 2**30


def apply_controller(mod) -> None:
    cls = getattr(mod, CONTROLLER_CLASS, None)
    fn = vars(cls).get("save_checkpoint") if isinstance(cls, type) else None
    if fn is None:
        logger.warning("gb10_sf_save: %s.%s.save_checkpoint not found; cache not released at saves",
                       mod.__name__, CONTROLLER_CLASS)
        return
    if getattr(fn, "_gb10_sf_save", False):
        return

    @functools.wraps(fn)
    def save_checkpoint(self, *args, **kwargs):
        freed = release_cached()
        logger.warning("gb10_sf_save: %.1f GiB of cached CUDA blocks released before the checkpoint", freed)
        try:
            return fn(self, *args, **kwargs)
        finally:
            release_cached()

    save_checkpoint._gb10_sf_save = True
    cls.save_checkpoint = save_checkpoint
