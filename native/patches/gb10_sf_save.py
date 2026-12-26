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

The method is rebuilt from the installed SpecForge's own source with only those
two expressions changed; if either is missing (another SpecForge), it logs a
warning and leaves the method alone. Enabled by GB10_SF_SAVE=1
(../train/dflash2/specforge/sf-muse.sh sets it for the trainer).
SpecForge is MIT-licensed (sgl-project); nothing of it is copied here.
"""

from __future__ import annotations

import inspect
import logging
import textwrap

logger = logging.getLogger("gb10_sf_save")

TARGET_MODULE = "specforge.training.backend"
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
