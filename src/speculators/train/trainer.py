import json
import logging
import time
import warnings
from collections.abc import Callable
from contextlib import nullcontext
from pathlib import Path
from typing import Literal, NamedTuple

import torch
import torch.distributed as dist
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions,
    set_model_state_dict,
)
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader
from tqdm import TqdmExperimentalWarning
from tqdm.rich import tqdm
from transformers import (
    get_cosine_schedule_with_warmup,
    get_linear_schedule_with_warmup,
)

from speculators.model import SpeculatorModel
from speculators.train.checkpointer import (
    BaseCheckpointer,
    DistributedCheckpointer,
    SingleGPUCheckpointer,
)
from speculators.train.distributed import (
    apply_fully_sharded,
    broadcast_module_state_from_rank0,
    get_dp_group,
    get_local_rank,
    get_rank,
    get_sp_rank,
    get_sp_size,
    is_distributed,
    reduce_sp_gradients,
)
from speculators.train.graceful_shutdown import with_graceful_shutdown
from speculators.train.optimizers import build_optimizers
from speculators.train.recovery import BatchRecoveryCoordinator
from speculators.train.sequence_parallel import split_batch_for_sp
from speculators.train.utils import normalize_counted_metrics

root_logger = logging.getLogger("speculators")
metric_logger = logging.getLogger("speculators.metrics")
logging.getLogger("httpx").setLevel(logging.WARNING)  # silence per-request HTTP logs


def _all_reduce_metrics(metrics: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Sum packed FP32 values and INT64 counts across ranks.

    Metric producers must emit the same keys and dtype families on every rank.
    """
    float_keys: list[str] = []
    int_keys: list[str] = []
    for key in sorted(metrics):
        keys = float_keys if metrics[key].is_floating_point() else int_keys
        keys.append(key)

    reduced: dict[str, torch.Tensor] = {}
    for keys, dtype in ((float_keys, torch.float32), (int_keys, torch.int64)):
        if keys:
            packed = torch.stack([metrics[k].reshape(()) for k in keys]).to(dtype)
            dist.all_reduce(packed, op=dist.ReduceOp.SUM)
            reduced.update(zip(keys, packed, strict=True))
    return reduced


class _StepTimer:
    # Each mark()/now() forces an accelerator.synchronize to capture true GPU time.
    # This serialises the CUDA pipeline, so profiled steps are slower; keep
    # log_freq > 1 in perf-sensitive runs.
    # Caveat: with log_freq > 1, "start" falls back to an unsynchronized
    # timestamp from the end of the previous *unlogged* step, so start-relative
    # fields (fetch_ms, step_ms, queue_ms) also absorb any GPU backlog still
    # draining from that step. Phase-relative fields (fwd/bwd/opt/h2d/clip_ms)
    # are unaffected, as every mark synchronizes.
    def __init__(self, enabled: bool = False):
        self.enabled = enabled
        self._marks: dict[str, float] = {}
        self._memory: dict[str, float] = {}

    def reset(self, enabled: bool) -> None:
        self.enabled = enabled
        self._marks.clear()
        self._memory.clear()

    def mark(self, name: str) -> None:
        if self.enabled:
            torch.accelerator.synchronize()
            self._marks[name] = time.perf_counter()
            if torch.accelerator.is_available():
                acc = torch.accelerator.current_accelerator()
                # torch.accelerator.memory_allocated() may raise on backends
                # whose allocator is not a c10::CachingDeviceAllocator (e.g.
                # Ascend NPU, where torch_npu registers its own
                # NPUCachingAllocator). Fall back to the backend-native API
                # via torch.<device_type>.  This assumes the backend
                # package (e.g. torch_npu) has already been imported by the
                # environment so that torch.<device_type> is populated.
                try:
                    mem_bytes = torch.accelerator.memory_allocated()
                except RuntimeError:
                    if acc is None:
                        root_logger.debug(
                            "accelerator is None, skipping memory tracking"
                        )
                        return
                    backend = getattr(torch, acc.type, None)
                    if backend is None or not hasattr(backend, "memory_allocated"):
                        root_logger.debug(
                            "no backend-native memory_allocated for %s, skipping",
                            acc.type,
                        )
                        return
                    root_logger.debug(
                        "using backend-native memory_allocated for %s", acc.type
                    )
                    mem_bytes = backend.memory_allocated()
                self._memory[name] = mem_bytes / (1024**2)

    def mark_value(self, name: str, value: float) -> None:
        if self.enabled:
            self._marks[name] = value

    def now(self) -> float | None:
        if not self.enabled:
            return None
        torch.accelerator.synchronize()
        return time.perf_counter()

    def profile(self, num_tokens: int) -> dict | None:
        if not self.enabled:
            return None
        m = self._marks
        fetch_ms = (m["fetch"] - m["start"]) * 1000
        step_ms = (m["opt"] - m["start"]) * 1000
        result: dict = {
            "fetch_ms": fetch_ms,
            "fwd_ms": (m["fwd"] - m["fetch"]) * 1000,
            "bwd_ms": (m["bwd"] - m["fwd"]) * 1000,
            "opt_ms": (m["opt"] - m["bwd"]) * 1000,
            "step_ms": step_ms,
            "tokens_per_s": num_tokens / (step_ms / 1000) if step_ms > 0 else 0.0,
            "fetch_frac": fetch_ms / step_ms if step_ms > 0 else 0.0,
            "queue_ms": (m["queue"] - m["start"]) * 1000,
            "h2d_ms": (m["fetch"] - m["pre_h2d"]) * 1000,
            "clip_ms": (m["bwd"] - m.get("pre_clip", m["bwd"])) * 1000,
        }
        if self._memory:
            result["memory_mb"] = dict(self._memory)
        return result


warnings.filterwarnings("ignore", category=TqdmExperimentalWarning)
MIN_STEP_PCT = 0.25

# Bound circuit-breaker detection latency without synchronizing every batch.
_RECOVERY_SYNC_INTERVAL = 50

# Bound rank skew before the validation metrics reduction.
_VAL_SYNC_INTERVAL = 50

# Training state is fp32 whatever the frozen weights are stored in. The default
# is `model.dtype`, which just takes the first floating parameter it finds, so
# precasting a frozen head could silently make the whole load bf16.
_CHECKPOINT_FLOAT_DTYPE = torch.float32


def _should_sync_recovery(
    step: int,
    total_steps: int,
    *,
    will_stop: bool = False,
) -> bool:
    return (
        will_stop
        or step == total_steps
        or (_RECOVERY_SYNC_INTERVAL > 0 and step % _RECOVERY_SYNC_INTERVAL == 0)
    )


class TrainerConfig(NamedTuple):
    lr: float
    num_epochs: int
    save_path: str
    resume_from_checkpoint: bool = False
    train_call_kwargs: dict | None = None
    val_call_kwargs: dict | None = None
    optimizer: Literal["adamw", "muon"] = "adamw"
    optimizer_implementation: Literal["fused", "eager"] = "fused"
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    muon_lr: float = 0.02
    muon_momentum: float = 0.95
    muon_weight_decay: float = 0.1
    muon_ns_steps: int = 5
    muon_adjust_lr_fn: str = "match_rms_adamw"
    muon_fsdp_whole_matrix: bool = False
    scheduler_type: Literal["linear", "cosine", "none"] = "linear"
    scheduler_warmup_steps: int | None = None
    scheduler_warmup_ratio: float | None = None
    scheduler_total_steps: int | None = None
    scheduler_num_cosine_cycles: float = 0.5
    checkpoint_freq: float = 1
    checkpoint_step_interval: int | None = None
    save_best: bool = False
    hidden_states_dtype: torch.dtype = torch.bfloat16
    log_freq: int = 1
    fsdp_shard: bool = False
    fsdp_replicate_frozen: bool = False
    gradient_checkpointing: bool = False
    max_steps: int | None = None
    gradient_accumulation_steps: int = 1
    # Configured packed sequence width, forwarded to the model so SP mismatch
    # errors can report both the actual and the configured value.
    total_seq_len: int | None = None


def _resolve_scheduler_steps(
    config: TrainerConfig,
    train_loader_len: int,
) -> tuple[int, int]:
    """Resolve ``(warmup_steps, total_steps)`` for the LR scheduler.

    Explicit ``scheduler_warmup_steps`` wins; otherwise ``scheduler_warmup_ratio``
    (a fraction of total steps, validated to ``[0, 1]``) is used; otherwise the
    default of 1% of the resolved total steps. ``scheduler_total_steps`` defaults
    to ``max_steps`` when set, else ``num_epochs * train_loader_len`` (in
    optimizer steps: divided by ``gradient_accumulation_steps``), so the LR
    decays over the same horizon ``max_steps`` stops the loop at.
    """
    default_total_steps = (config.num_epochs * train_loader_len) // max(
        config.gradient_accumulation_steps, 1
    )
    scheduler_total_steps = (
        config.scheduler_total_steps
        if config.scheduler_total_steps is not None
        else config.max_steps
        if config.max_steps is not None
        else default_total_steps
    )

    if config.scheduler_warmup_steps is not None:
        scheduler_warmup_steps = config.scheduler_warmup_steps
        if config.scheduler_warmup_ratio is not None:
            warnings.warn(
                "Both scheduler_warmup_steps and scheduler_warmup_ratio are set; "
                "using scheduler_warmup_steps.",
                stacklevel=2,
            )
    elif config.scheduler_warmup_ratio is not None:
        if not 0 <= config.scheduler_warmup_ratio <= 1:
            raise ValueError("scheduler_warmup_ratio must be between 0 and 1.")
        scheduler_warmup_steps = int(
            scheduler_total_steps * config.scheduler_warmup_ratio
        )
    else:
        scheduler_warmup_steps = scheduler_total_steps // 100

    return scheduler_warmup_steps, scheduler_total_steps


class Trainer:
    def __init__(
        self,
        model: SpeculatorModel,
        config: TrainerConfig,
        train_loader: DataLoader,
        val_loader: DataLoader | None = None,
    ):
        self.model = model
        self.config = config
        self.local_rank = get_local_rank()
        self.rank = get_rank()
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.is_distributed = is_distributed()
        # DFlash-family drafts shard the sequence inside the model instead of
        # splitting the batch in the trainer.
        self._sp_splits_batch = getattr(model, "_sp_splits_batch", True)
        # The model cannot know the configured packed width (it is a data
        # config value), but it needs it to report a useful mismatch error when
        # a real batch has a different length under SP.
        if config.total_seq_len is not None:
            model._configured_seq_len = config.total_seq_len
        self.resume_from_checkpoint = config.resume_from_checkpoint
        acc = torch.accelerator.current_accelerator()
        self.device_type = acc.type if acc is not None else "cuda"
        checkpointer_class: type[BaseCheckpointer] = (
            DistributedCheckpointer
            if self.is_distributed and config.fsdp_shard
            else SingleGPUCheckpointer
        )
        self.checkpointer: BaseCheckpointer = checkpointer_class(self.config.save_path)

        self.setup_trainer()
        self.setup_model()
        self.setup_optimizer()

    def _training_state_path(self, epoch: int) -> Path:
        return self.checkpointer.path / str(epoch) / "training_state.json"

    def _loader_state_path(self, epoch: int) -> Path:
        # Streaming loader state (consumed-record bitmap) is per-rank, so each
        # rank snapshots its own file next to the rank-0 training state.
        return (
            self.checkpointer.path / str(epoch) / f"loader_state_rank{self.rank}.json"
        )

    def _save_training_state(self, epoch: int, local_step: int) -> None:
        if not self.is_distributed or dist.get_rank() == 0:
            state = {
                "epoch": epoch,
                "local_step": local_step,
                "global_step": self.global_step,
                # Topology snapshot for resume validation (02 §2.12): the MVP
                # only supports resuming with the same sp_size / world_size.
                "sp_size": get_sp_size(),
                "world_size": dist.get_world_size() if self.is_distributed else 1,
            }
            p = self._training_state_path(epoch)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(state))
        loader_state = getattr(self.train_loader, "state_dict", None)
        if callable(loader_state):
            p = self._loader_state_path(epoch)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(loader_state()))

    def _load_loader_state(self) -> dict | None:
        """Load this epoch's loader state, or ``None`` when it is absent.

        Same policy as :meth:`_load_training_state`: an unreadable file is a hard
        error rather than an empty state.  Silently returning ``{}`` would make
        the streaming loader re-consume records the checkpoint already trained
        on (and, under SP, hide the inconsistency behind a successful resume).
        """
        epoch = self.checkpointer.previous_epoch
        p = self._loader_state_path(epoch)
        if not p.exists():
            return None
        try:
            state = json.loads(p.read_text())
        except (json.JSONDecodeError, OSError) as e:
            raise ValueError(
                f"Checkpoint at epoch {epoch} exists but its loader state {p} "
                f"is unreadable ({e}); refusing to resume with an unknown set "
                "of already-consumed records."
            ) from e
        if not isinstance(state, dict):
            raise ValueError(
                f"loader state {p} must be a JSON object, got "
                f"{type(state).__name__}; refusing to resume."
            )
        return state

    def _load_training_state(self) -> dict | None:
        """Load this epoch's training state, or ``None`` when it is absent.

        A *present* but unreadable file is a hard error: silently treating it as
        empty would restart the epoch from step 0 and, under sequence
        parallelism, would skip the resume-topology check entirely.
        """
        epoch = self.checkpointer.previous_epoch
        p = self._training_state_path(epoch)
        if not p.exists():
            return None
        try:
            state = json.loads(p.read_text())
        except (json.JSONDecodeError, OSError) as e:
            raise ValueError(
                f"Checkpoint at epoch {epoch} exists but its training state "
                f"{p} is unreadable ({e}); refusing to resume from an "
                "inconsistent step/topology record."
            ) from e
        if not isinstance(state, dict):
            # Valid JSON of the wrong shape (list/str/number): the callers rely
            # on ``.get``, so reject it instead of raising AttributeError later.
            raise ValueError(
                f"training state {p} must be a JSON object, got "
                f"{type(state).__name__}; refusing to resume."
            )
        return state

    def _validate_resume_topology(self, state: dict | None) -> None:
        """Refuse to resume a checkpoint produced with a different topology.

        ``training_state.json`` written by this process carries ``sp_size`` and
        ``world_size``. Optimizer/FSDP sharding is not portable across
        topologies, so a mismatch is a hard error (02 §2.12). Checkpoints
        without topology metadata (pre-SP, or a directory that only holds
        weights) can only be resumed with ``sp_size == 1``; under SP we cannot
        prove the sharding matches, so they are rejected.
        """
        current_sp = get_sp_size()
        current_world = dist.get_world_size() if self.is_distributed else 1
        if not state:
            # No training_state.json at all (or an empty object).
            if current_sp > 1:
                raise ValueError(
                    "Checkpoint has no training_state.json (no topology "
                    f"metadata) but the current run uses sp_size={current_sp}: "
                    "cannot verify that the checkpoint was produced with the "
                    "same sequence-parallel topology, refusing to resume."
                )
            root_logger.warning(
                "Checkpoint has no training_state.json; resuming without a "
                "step record (safe only because sp_size=1)."
            )
            return
        checkpoint_sp = state.get("sp_size")
        checkpoint_world = state.get("world_size")
        if checkpoint_sp is None and checkpoint_world is None:
            root_logger.warning(
                "Checkpoint has no topology metadata (pre-SP format); "
                "assuming it was saved with sp_size=1."
            )
            if current_sp > 1:
                raise ValueError(
                    "Refusing to resume a pre-SP checkpoint (no topology "
                    f"metadata) with sp_size={current_sp}: resuming across "
                    "topologies is not supported."
                )
            return
        if checkpoint_sp is not None and checkpoint_sp != current_sp:
            raise ValueError(
                f"Checkpoint was saved with sp_size={checkpoint_sp} but the "
                f"current run uses sp_size={current_sp}; resuming across "
                "topologies is not supported (02 §2.12)."
            )
        if checkpoint_world is not None and checkpoint_world != current_world:
            raise ValueError(
                f"Checkpoint was saved with world_size={checkpoint_world} but "
                f"the current run has world_size={current_world}; resuming "
                "across topologies is not supported (02 §2.12)."
            )

    def setup_trainer(self):
        if self.checkpointer.previous_epoch != -1:
            root_logger.info(f"Found checkpoint at {self.checkpointer.prev_path}.")
            self.current_epoch = self.checkpointer.previous_epoch + 1
            if self.resume_from_checkpoint:
                # Check if this was a mid-epoch checkpoint — if so, resume
                # from within that epoch rather than jumping to the next one.
                state = self._load_training_state()
                self._validate_resume_topology(state)
                is_mid_epoch = (
                    state
                    and state.get("epoch") == self.checkpointer.previous_epoch
                    and state.get("local_step", 0) > 0  # 0 means end-of-epoch
                )
                if is_mid_epoch:
                    # Resume within the same epoch from the exact step.
                    self.current_epoch = state["epoch"]
                    self._resume_local_step = state["local_step"]
                    self._resume_global_step = state.get("global_step", 0)
                    root_logger.info(
                        f"Resuming mid-epoch from epoch={self.current_epoch} "
                        f"local_step={self._resume_local_step} "
                        f"global_step={self._resume_global_step}."
                    )
                else:
                    # End-of-epoch or no state — advance to next epoch.
                    self._resume_local_step = 0
                    resume_global = state.get("global_step", 0) if state else 0
                    self._resume_global_step = resume_global
                    root_logger.info(
                        f"Resuming training on epoch {self.current_epoch}."
                    )
                # Streaming loader resume: restore the per-rank consumed-record
                # bitmap (no-op for torch loaders, which have no state_dict).
                # A mid-epoch bitmap prunes already-trained records; an
                # end-of-epoch one is cleared by the next set_epoch anyway.
                load_loader_state = getattr(self.train_loader, "load_state_dict", None)
                if callable(load_loader_state):
                    loader_state = self._load_loader_state()
                    if loader_state:
                        load_loader_state(loader_state)
                        root_logger.info(
                            "Restored streaming loader state: "
                            f"{len(loader_state.get('consumed', ()))} records "
                            "marked consumed."
                        )
            else:
                root_logger.warning(
                    "`resume_from_checkpoint` is False, starting "
                    "training from scratch. This will overwrite the "
                    f"existing checkpoints in {self.checkpointer.path}."
                )
                self.current_epoch = 0
                self._resume_local_step = 0
                self._resume_global_step = 0
        else:
            root_logger.info(
                "No previous training checkpoint found in "
                f"'{self.checkpointer.path}'. Starting fresh training run."
            )
            self.current_epoch = 0
            self._resume_local_step = 0
            self._resume_global_step = 0
        self.global_step = self._resume_global_step
        self.best_val_loss = float("inf")

        if self.resume_from_checkpoint and self.checkpointer.previous_epoch != -1:
            saved = self.checkpointer.load_best_val_loss()
            if saved is not None:
                self.best_val_loss = saved
                root_logger.info(
                    f"Restored best_val_loss={self.best_val_loss:.6f} from checkpoint"
                )

    def _precast_frozen_linear_weights(self):
        """Store frozen linear weights in the autocast dtype.

        Trainable weights keep their fp32 master copy.
        """
        if self.is_distributed and self.config.fsdp_shard:
            # FSDP2 all-gathers in the autocast dtype, and one parameter
            # group must share a single original dtype.
            return

        dtype = self.config.hidden_states_dtype
        converted = 0
        for module in self.model.modules():
            if not isinstance(module, torch.nn.Linear):
                continue
            for name in ("weight", "bias"):
                param = getattr(module, name, None)
                if (
                    param is None
                    or param.requires_grad
                    or not param.is_floating_point()
                    or param.dtype == dtype
                ):
                    continue
                param.data = param.data.to(dtype)
                converted += param.numel()
        if converted:
            root_logger.info(f"Cast {converted:,} frozen linear parameters to {dtype}")

    def setup_model(self):
        # Verify model is compatible with training infrastructure
        SpeculatorModel.verify_training_compatible(self.model)

        # Must run before wrapping or checkpoint load; both read the dtype
        # the parameters already have.
        self._precast_frozen_linear_weights()

        # Enable gradient checkpointing BEFORE FSDP/DDP wrapping to save
        # activation memory at the cost of recomputation during backward.
        # Each decoder layer's forward is checkpointed: only the layer input
        # is saved for backward; intermediate activations (MLP, attention)
        # are recomputed. Saves ~10 GB for 5-layer DSpark with 32K seq.
        if self.config.gradient_checkpointing:
            if not self.model.supports_gradient_checkpointing:
                raise ValueError(
                    f"{type(self.model).__name__} does not support "
                    "gradient checkpointing"
                )
            self.model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
            root_logger.info("Gradient checkpointing enabled")
            _n_has = sum(
                1
                for _m in self.model.modules()
                if hasattr(_m, "gradient_checkpointing")
            )
            _n_on = sum(
                1
                for _m in self.model.modules()
                if getattr(_m, "gradient_checkpointing", False)
            )
            root_logger.info(
                "GCL_PROBE_TRAINER: has_attr=%d enabled=%d" % (_n_has, _n_on)
            )

        load_checkpoint = (
            self.resume_from_checkpoint and self.checkpointer.previous_epoch != -1
        )

        if not self.is_distributed:
            self.model.to(self.local_rank)  # type: ignore[arg-type]
            if load_checkpoint:
                self.checkpointer.load_model_state_dict(
                    self.model, float_dtype=_CHECKPOINT_FLOAT_DTYPE
                )
            return

        if self.config.fsdp_shard:
            self._setup_model_fsdp(load_checkpoint)
        else:
            self._setup_model_ddp(load_checkpoint)

    def _setup_model_fsdp(self, load_checkpoint: bool):
        """Wrap the model with FSDP, then restore or broadcast its weights."""
        # Capture full state dict on rank 0 before FSDP sharding
        full_state_dict = {}
        if not load_checkpoint and dist.get_rank() == 0:
            full_state_dict = self.model.state_dict()

        apply_fully_sharded(
            self.model,
            param_dtype=self.config.hidden_states_dtype,
            replicate_frozen=self.config.fsdp_replicate_frozen,
        )

        if load_checkpoint:
            self.checkpointer.load_model_state_dict(
                self.model, float_dtype=_CHECKPOINT_FLOAT_DTYPE
            )
        else:
            # Broadcast full state dict from rank 0 to all ranks
            set_model_state_dict(
                self.model,
                full_state_dict,
                options=StateDictOptions(
                    full_state_dict=True,
                    broadcast_from_rank0=True,
                    strict=False,
                ),
            )
            del full_state_dict
            dist.barrier()

    def _setup_model_ddp(self, load_checkpoint: bool):
        self.model.to(self.local_rank)  # type: ignore[arg-type]

        if load_checkpoint and dist.get_rank() == 0:
            self.checkpointer.load_model_state_dict(
                self.model, float_dtype=_CHECKPOINT_FLOAT_DTYPE
            )

        # Broadcast rank 0's parameters *and buffers* over the world group, not
        # just the DP group.  With SP the DP groups are strided ({0,2}, {1,3},
        # ...), so only one of them contains global rank 0; relying on DDP's own
        # group-scoped broadcast would hand rank 1's freshly-initialised weights
        # (and buffers) to its DP peers and silently resume from a random model.
        broadcast_module_state_from_rank0(self.model)
        dist.barrier()

        # DDP averages gradients over the strided DP group only: SP ranks hold
        # sequence slices of the *same* samples, so their contributions must be
        # summed by reduce_sp_gradients() instead of averaged by DDP.
        dp_group = get_dp_group()
        self.model = DistributedDataParallel(  # type: ignore[assignment]
            self.model, process_group=dp_group
        )

    def setup_optimizer(self):
        # Setup optimizer(s). The "muon" option returns two optimizers (Muon for the
        # 2D weight matrices, AdamW for everything else); "adamw" returns a single one.
        self.optimizers = build_optimizers(self.model, self.config)
        last_epoch = -1
        if self.resume_from_checkpoint and self.checkpointer.previous_epoch != -1:
            self.checkpointer.load_optimizer_state_dict(
                self.model, self.optimizers, float_dtype=_CHECKPOINT_FLOAT_DTYPE
            )
            last_epoch = self.checkpointer.previous_epoch

        # Setup scheduler(s) — one per optimizer so each optimizer's base LR (e.g.
        # Muon's higher LR vs AdamW's) is warmed up / decayed independently.
        if self.config.scheduler_type == "none":
            self.schedulers: list[torch.optim.lr_scheduler.LRScheduler] = []
            return

        scheduler_warmup_steps, scheduler_total_steps = _resolve_scheduler_steps(
            self.config, len(self.train_loader)
        )

        def make_scheduler(opt: torch.optim.Optimizer):
            if self.config.scheduler_type == "linear":
                return get_linear_schedule_with_warmup(
                    opt,
                    num_warmup_steps=scheduler_warmup_steps,
                    num_training_steps=scheduler_total_steps,
                    last_epoch=last_epoch,
                )
            return get_cosine_schedule_with_warmup(
                opt,
                num_warmup_steps=scheduler_warmup_steps,
                num_training_steps=scheduler_total_steps,
                num_cycles=self.config.scheduler_num_cosine_cycles,
                last_epoch=last_epoch,
            )

        self.schedulers = [make_scheduler(opt) for opt in self.optimizers]

        if self.resume_from_checkpoint and self.checkpointer.previous_epoch != -1:
            self.checkpointer.load_scheduler_state_dict(self.schedulers)

    def _optimizers_zero_grad(self):
        for opt in self.optimizers:
            opt.zero_grad()

    def _optimizers_step(self):
        for opt in self.optimizers:
            opt.step()

    def _schedulers_step(self):
        for scheduler in self.schedulers:
            scheduler.step()

    def _prepare_resume_skip(self, epoch: int) -> int:
        """Prepare fast-skip state for mid-epoch resume and return skipped steps."""
        skip_steps = 0
        if epoch == getattr(self, "current_epoch", epoch):
            skip_steps = getattr(self, "_resume_local_step", 0)
            # Only skip once — clear after use.
            self._resume_local_step = 0

        # Fast-skip: slice the sampler's pre-generated batch list so we never
        # call __getitem__ (and thus never call vLLM) for skipped batches.
        sampler = self.train_loader.batch_sampler
        has_fast_skip_api = hasattr(sampler, "_generate_batches") and hasattr(
            sampler, "_cached_generated_batches"
        )
        if skip_steps > 0 and has_fast_skip_api:
            all_batches = sampler._generate_batches(epoch)  # type: ignore[union-attr]  # noqa: SLF001
            remaining = all_batches[skip_steps:]
            # Temporarily override the sampler cache with the sliced list.
            sampler._cached_generated_batches = (  # type: ignore[union-attr]  # noqa: SLF001
                epoch,
                remaining,
            )
            root_logger.info(
                f"Fast-skipping {skip_steps} batches via sampler slice "
                f"(no vLLM calls for skipped batches). "
                f"epoch={epoch}, global_step={self.global_step}."
            )
        elif skip_steps > 0 and hasattr(self.train_loader, "load_state_dict"):
            # Streaming loader: the restored consumed-record bitmap already
            # prunes trained records, so there is nothing to step-replay; the
            # remaining batches are exactly the untrained ones.
            root_logger.info(
                "Streaming loader resume: consumed-record bitmap already "
                "skips trained records; not replaying steps."
            )
            skip_steps = 0
        elif skip_steps > 0:
            root_logger.warning(
                "Sampler lacks fast-skip API; resume will replay "
                f"{skip_steps} batches from the start of the epoch."
            )
        return skip_steps

    def train_epoch(
        self,
        epoch: int,
        *,
        step_callback: Callable[[], None] | None = None,
    ):
        self.model.train()
        if hasattr(self.train_loader.batch_sampler, "set_epoch"):
            self.train_loader.batch_sampler.set_epoch(epoch)  # type: ignore[union-attr]

        # Capture full-epoch step count before any resume fast-skip mutation.
        num_steps = len(self.train_loader)

        # Determine how many batches to skip for mid-epoch resume.
        skip_steps = self._prepare_resume_skip(epoch)

        train_loader = self.train_loader
        if self.rank == 0:
            train_loader = tqdm(train_loader, desc=f"Epoch {epoch}")  # type: ignore[assignment]

        step_interval = None
        if self.config.checkpoint_step_interval is not None:
            step_interval = self.config.checkpoint_step_interval
        elif self.config.checkpoint_freq < 1:
            step_interval = max(1, round(num_steps * self.config.checkpoint_freq))
        t_before_fetch = time.perf_counter()
        timer = _StepTimer()
        recovery = BatchRecoveryCoordinator("training")
        remaining_steps = len(self.train_loader)
        for local_step_rel, batch in enumerate(train_loader, 1):
            # local_step is 1-based index into the *full* epoch (not the slice).
            local_step = local_step_rel + skip_steps
            timer.reset(self.global_step % self.config.log_freq == 0)

            timer.mark_value("start", t_before_fetch)
            will_stop = (
                self.config.max_steps is not None
                and self.global_step + 1 >= self.config.max_steps
            )
            timer.mark("queue")
            recovery.consume(
                batch,
                synchronize=_should_sync_recovery(
                    local_step_rel,
                    remaining_steps,
                    will_stop=will_stop,
                ),
            )
            timer.mark("pre_h2d")
            gpu_batch = {
                k: v.to(self.local_rank, non_blocking=True)
                if isinstance(v, torch.Tensor)
                else v
                for k, v in batch.items()
            }

            if self._sp_splits_batch:
                # Split-mode models (eagle3/peagle) consume a sequence-sharded
                # batch.  DFlash-family models shard internally and keep the full
                # batch (`_sp_splits_batch = False`).
                gpu_batch = split_batch_for_sp(gpu_batch, get_sp_rank(), get_sp_size())

            with torch.autocast(
                self.device_type, dtype=self.config.hidden_states_dtype
            ):
                timer.mark("fetch")
                _draft_tokens, loss, metrics = self.model(
                    **gpu_batch, **(self.config.train_call_kwargs or {})
                )

            timer.mark("fwd")

            grad_accum = self.config.gradient_accumulation_steps
            is_sync_step = (local_step_rel % grad_accum == 0) or (
                local_step_rel == num_steps
            )
            sync_context = nullcontext() if is_sync_step else self.model.no_sync()  # type: ignore[operator]

            with sync_context:
                scaled_loss = loss / grad_accum
                scaled_loss.backward()

            if not is_sync_step:
                t_before_fetch = time.perf_counter()
                continue

            # Sequence-parallel gradient reduction: exactly once per optimizer
            # step, after the accumulation loop and before clipping, so the clip
            # norm is the global one.  No-op when sp_size == 1.
            reduce_sp_gradients(self.model)

            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)

            metrics["error_records_sum"] = torch.full(
                (), batch["error_records"], dtype=torch.int64, device=loss.device
            )
            metrics["error_records_total"] = torch.full(
                (),
                int(self.rank == 0),
                dtype=torch.int64,
                device=loss.device,
            )

            timer.mark("bwd")
            self._optimizers_step()
            self._optimizers_zero_grad()

            current_lrs = {
                type(opt).__name__: opt.param_groups[0]["lr"] for opt in self.optimizers
            }
            self._schedulers_step()
            timer.mark("opt")
            t_before_fetch = timer.now() or time.perf_counter()

            profile = None
            if timer.enabled:
                num_tokens = int((gpu_batch["document_ids"] != -1).sum().item())
                # Each SP rank only processes 1/sp_size of the sequence.
                num_tokens = max(1, num_tokens // max(1, get_sp_size()))
                profile = timer.profile(num_tokens)
                if self.is_distributed:
                    metrics = _all_reduce_metrics(metrics)

                metrics = {k: v.item() for k, v in metrics.items()}
                world_size = dist.get_world_size() if self.is_distributed else 1
                metrics = normalize_counted_metrics(
                    metrics, world_size, num_batches=accum
                )
                lr_info = (
                    current_lrs
                    if len(current_lrs) > 1
                    else next(iter(current_lrs.values()))
                )
                metric_logger.info(
                    {
                        "train": metrics,
                        "profile": profile,
                        "epoch": epoch,
                        "lr": lr_info,
                        "global_step": self.global_step,
                    },
                    extra={"step": self.global_step},
                )
            self.global_step += 1
            try:  # HOSTCENSUS probe (read-only, node-leader ranks, every 5 steps)
                from speculators.train.hostcensus import host_census_probe

                host_census_probe(self, self.global_step)
            except Exception:  # noqa: BLE001, S110
                pass
            if step_callback is not None:
                step_callback()

            if (
                self.config.max_steps is not None
                and self.global_step >= self.config.max_steps
            ):
                break

            if (
                step_interval is not None
                and not self.config.save_best
                and local_step % step_interval == 0
                and num_steps - local_step >= step_interval * MIN_STEP_PCT
                # Avoid saving back to back ay the end of each epoch
            ):
                self.maybe_save_checkpoint(epoch, local_step=local_step)

    def _maybe_val_sync(self, batch_index: int) -> None:
        if not self.is_distributed or _VAL_SYNC_INTERVAL <= 0:
            return
        if batch_index > 0 and batch_index % _VAL_SYNC_INTERVAL == 0:
            dist.barrier()

    @torch.no_grad()
    def val_epoch(self, epoch: int) -> dict[str, float] | None:
        if self.val_loader is None:
            return None
        self.model.eval()
        # Leave the validation sampler on its initial epoch. Re-packing the val
        # split every epoch changes the per-batch averaging, so loss_epoch would
        # move for an unchanged model and checkpoint_best would compare epochs on
        # different batches.
        val_loader = self.val_loader
        if self.rank == 0:
            val_loader = tqdm(val_loader, desc=f"Epoch {epoch}")  # type: ignore[assignment]

        accumulated: dict[str, torch.Tensor] = {}
        num_batches = len(val_loader)
        recovery = BatchRecoveryCoordinator("validation")
        for i, batch in enumerate(val_loader):
            self._maybe_val_sync(i)
            recovery.consume(
                batch,
                synchronize=_should_sync_recovery(i, num_batches - 1),
            )
            gpu_batch = {
                k: v.to(self.local_rank, non_blocking=True)
                if isinstance(v, torch.Tensor)
                else v
                for k, v in batch.items()
            }

            if self._sp_splits_batch:
                gpu_batch = split_batch_for_sp(gpu_batch, get_sp_rank(), get_sp_size())

            with torch.autocast(
                self.device_type, dtype=self.config.hidden_states_dtype
            ):
                _draft_tokens, _loss, metrics = self.model(
                    **gpu_batch, **self._model_call_kwargs(self.config.val_call_kwargs)
                )

            for k, v in metrics.items():
                acc = accumulated.get(k)
                accumulated[k] = v.float() if acc is None else acc + v.float()

        val_metrics: dict[str, float] = {}
        if accumulated:
            if self.is_distributed:
                accumulated = _all_reduce_metrics(accumulated)
            val_metrics = {k: v.item() for k, v in accumulated.items()}

        world_size = dist.get_world_size() if self.is_distributed else 1
        val_metrics = normalize_counted_metrics(
            val_metrics, world_size, num_batches=num_batches
        )
        val_metrics = {f"{k}_epoch": v for k, v in val_metrics.items()}

        metric_logger.info(
            {"val": val_metrics, "epoch": epoch}, extra={"step": self.global_step}
        )

        return val_metrics

    def maybe_save_checkpoint(self, epoch: int | str, local_step: int = 0):
        if epoch != "interrupted" and (
            self.config.save_best
            or (
                self.config.checkpoint_freq >= 1
                and isinstance(epoch, int)
                and epoch != 0
                and (epoch + 1) % self.config.checkpoint_freq != 0
            )
        ):
            return

        root_logger.info(f"Saving checkpoint to {self.checkpointer.path / str(epoch)}")
        self.checkpointer.save_checkpoint(self.model, self.optimizers, epoch)
        if self.schedulers:
            self.checkpointer.save_scheduler_state_dict(self.schedulers, epoch)
        if isinstance(epoch, int):
            self._save_training_state(epoch, local_step)
            # Create a human-readable symlink for checkpoint readability.
            # e.g. epoch0_step16626 -> 0/ (mid) or epoch0_end -> 0/ (end)
            if not self.is_distributed or dist.get_rank() == 0:
                ckpt_dir = self.checkpointer.path
                suffix = f"step{local_step}" if local_step > 0 else "end"
                link_name = ckpt_dir / f"epoch{epoch}_{suffix}"
                target = Path(str(epoch))  # relative symlink
                # Remove any previous link for this epoch
                for old in ckpt_dir.glob(f"epoch{epoch}_*"):
                    if old.is_symlink():
                        old.unlink()
                link_name.symlink_to(target)
        root_logger.info(f"Checkpoint saved to {self.checkpointer.path / str(epoch)}")

    def maybe_update_best(self, epoch: int, val_metrics: dict | None):
        if val_metrics is None or "loss_epoch" not in val_metrics:
            return
        if val_metrics["loss_epoch"] >= self.best_val_loss:
            return

        if self.config.save_best:
            self.checkpointer.save_checkpoint(self.model, self.optimizers, epoch)
            if self.schedulers:
                self.checkpointer.save_scheduler_state_dict(self.schedulers, epoch)
            # maybe_save_checkpoint returns early when save_best is set, so the
            # end-of-epoch cursor has to be written here or resume restarts at 0.
            self._save_training_state(epoch, 0)
        elif self.config.checkpoint_freq >= 1 and not (
            epoch == 0 or (epoch + 1) % int(self.config.checkpoint_freq) == 0
        ):
            return

        self.best_val_loss = val_metrics["loss_epoch"]
        self.checkpointer.save_val_metrics(epoch, val_metrics)
        self.checkpointer.update_best_symlink(epoch)
        root_logger.info(
            f"Updated checkpoint_best -> {epoch} (loss_epoch={self.best_val_loss:.6f})"
        )
        if self.config.save_best:
            self.checkpointer.cleanup_keep_only_best(best_epoch=epoch)

    @with_graceful_shutdown()
    def run_training(self):
        n_epochs = self.config.num_epochs
        for epoch in range(self.current_epoch, n_epochs):
            root_logger.info(f"Training epoch {epoch + 1}/{n_epochs} started")
            self.train_epoch(epoch)
            root_logger.info(f"Training epoch {epoch + 1}/{n_epochs} completed")

            if self.is_distributed:
                dist.barrier()

            self.maybe_save_checkpoint(epoch)

            if self.is_distributed:
                dist.barrier()

            val_metrics = None

            if self.val_loader is None:
                root_logger.warning("No val loader, skipping validation epoch")
            else:
                root_logger.info(f"Validation epoch {epoch + 1}/{n_epochs} started")
                val_metrics = self.val_epoch(epoch)
                root_logger.info(f"Validation epoch {epoch + 1}/{n_epochs} completed")

            if self.is_distributed:
                dist.barrier()

            self.maybe_update_best(epoch, val_metrics)

            if self.is_distributed:
                dist.barrier()
