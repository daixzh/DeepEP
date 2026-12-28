"""Source-X replay checks shared by the BF16 training test runners."""


def add_training_options(parser):
    parser.add_argument("--source-replay", action="store_true", help="Save source X and replay it during backward")
    parser.add_argument("--expert-backward-pipeline", action="store_true", help="Pipeline dX, SwiGLU and dW")
    parser.add_argument("--x-relay", action="store_true", help="Relay X through remote node proxies")


def training_options(args):
    return dict(
        source_replay=args.source_replay, expert_backward_pipeline=args.expert_backward_pipeline, x_relay=args.x_relay
    )


def require_training_config(parser, args, save, world, width):
    if save != "none" or args.hidden % 256 or args.ffn % 256 or not 1 <= args.topk <= 32:
        parser.error("balanced options require aligned BF16 dimensions, TopK from 1 through 32 and save mode none")
    if args.x_relay and not (0 < width < world and world % width == 0):
        parser.error("--x-relay requires at least two complete nodes")


def check_training(y, buffer):
    # Inspect the actual autograd call instead of repeating its selection predicate.
    ctx = y.grad_fn
    call = getattr(ctx, "call", None)
    if call is None or ctx.owner is not buffer or call.training._asdict() != training_options(buffer):
        raise AssertionError("balanced forward did not select the requested training options")
    if call.training.source_replay and (not call.direct_home or call.execution is not None or ctx.rebuild is not None):
        raise AssertionError("source replay retained execution weights or an external dispatch callback")


def logical_counts(buffer):
    """Return measured physical counts summed by logical expert outside the timed scopes."""
    import torch
    import torch.distributed as dist

    rank, world = buffer.rank, buffer.world_size
    home = buffer.home_experts
    counts = buffer.last_counts.cpu()
    mapping = buffer.last_plan.mapping[rank].cpu().long()
    if counts.dtype != torch.int32 or counts.shape != (buffer.physical_slots,) or mapping.shape != counts.shape:
        raise AssertionError("invalid physical counts or expert map")
    used = mapping >= 0
    if (counts < 0).any() or (counts[~used] != 0).any() or (mapping >= world * home).any():
        raise AssertionError("invalid count or unmapped physical expert")
    totals = torch.zeros(world * home, dtype=torch.int64)
    totals.index_add_(0, mapping[used], counts[used].long())
    dist.all_reduce(totals, group=buffer.group)
    return totals.view(world, home)[rank].to(torch.int32)
