// Quint formal specification for CoWFastLinear Point-A/B Trust-Region, Anchor Guard & Reanchor
module cow_point_ab {
  pure val INIT_HASH: int = 4242
  pure val MAX_ANCHOR_ERR: int = 115

  var base_hash: int
  var fast_b: int
  var snap_b: int
  var snap_anc: int
  var snap_loss: int
  var anchor_err: int
  var last_loss: int
  var rolled_back: bool
  var last_action: str

  action init = all {
    base_hash' = INIT_HASH,
    fast_b' = 0,
    snap_b' = 0,
    snap_anc' = 100,
    snap_loss' = 100,
    anchor_err' = 100,
    last_loss' = 100,
    rolled_back' = false,
    last_action' = "init",
  }

  action snapshot_point_a = all {
    base_hash' = base_hash,
    fast_b' = fast_b,
    snap_b' = fast_b,
    snap_anc' = anchor_err,
    snap_loss' = last_loss,
    anchor_err' = anchor_err,
    last_loss' = last_loss,
    rolled_back' = false,
    last_action' = "snapshot",
  }

  action guarded_adapt_step(cand_b: int, new_loss: int, new_anc: int, tag: str): bool = all {
    base_hash' = base_hash,
    snap_b' = fast_b,
    snap_anc' = anchor_err,
    snap_loss' = last_loss,
    last_action' = tag,
    if (new_loss < last_loss and new_anc <= MAX_ANCHOR_ERR) {
      all {
        fast_b' = cand_b,
        last_loss' = new_loss,
        anchor_err' = new_anc,
        rolled_back' = false,
      }
    } else {
      all {
        fast_b' = fast_b,
        last_loss' = last_loss,
        anchor_err' = anchor_err,
        rolled_back' = true,
      }
    },
  }

  action rollback_point_a = all {
    base_hash' = base_hash,
    fast_b' = snap_b,
    snap_b' = snap_b,
    snap_anc' = snap_anc,
    snap_loss' = snap_loss,
    anchor_err' = snap_anc,
    last_loss' = snap_loss,
    rolled_back' = true,
    last_action' = "rollback",
  }

  action damped_reanchor = all {
    base_hash' = base_hash,
    fast_b' = 0,
    snap_b' = snap_b,
    snap_anc' = snap_anc,
    snap_loss' = snap_loss,
    anchor_err' = anchor_err,
    last_loss' = last_loss,
    rolled_back' = false,
    last_action' = "damped_reanchor",
  }

  action step = any {
    snapshot_point_a,
    guarded_adapt_step(fast_b + 1, last_loss - 5, anchor_err, "adapt_ok"),
    guarded_adapt_step(fast_b + 50, last_loss - 20, 500, "adapt_reject_anc"),
    guarded_adapt_step(fast_b - 10, last_loss + 30, 100, "adapt_reject_loss"),
    rollback_point_a,
    damped_reanchor,
  }

  val inv_base_immutable: bool = (base_hash == INIT_HASH)
  val inv_anchor_safe: bool = (anchor_err <= MAX_ANCHOR_ERR)
}
