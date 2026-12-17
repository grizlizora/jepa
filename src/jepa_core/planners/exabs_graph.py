"""Latent graph shortest-path subgoal builder for ExAbs planning."""

from __future__ import annotations

import torch

from jepa_core.dynamics.viability_sdf import ViabilitySDF


def mask_momentum(z: torch.Tensor, q_dim: int) -> torch.Tensor:
    """Zero out momentum subspace p so viability SDF evaluates geometry q."""
    return torch.cat([z[..., :q_dim], torch.zeros_like(z[..., q_dim:])], dim=-1)


def _farthest_landmarks(q_all: torch.Tensor, max_landmarks: int) -> torch.Tensor:
    """Deterministic farthest-point landmark selection in q-space (O(N * K))."""
    sel = [0]
    min_d = (q_all - q_all[0:1]).norm(dim=-1)
    for _ in range(1, max_landmarks):
        nxt_i = int(min_d.argmax().item())
        sel.append(nxt_i)
        min_d = torch.minimum(min_d, (q_all - q_all[nxt_i : nxt_i + 1]).norm(dim=-1))
    return torch.tensor(sel, dtype=torch.long, device=q_all.device)


@torch.no_grad()
def graph_subgoals(
    sdf: ViabilitySDF,
    tau_max: float,
    z_0: torch.Tensor,
    z_goal: torch.Tensor,
    bank: torch.Tensor,
    num_waypoints: int,
    max_landmarks: int = 128,
) -> torch.Tensor | None:
    """Shortest safe latent path in slow geometry subspace q via O(K^2) landmarks."""
    n_tr, t_len, d = bank.shape
    q_dim = d // 2
    nodes = bank.reshape(-1, d)
    compressed = nodes.size(0) > max_landmarks
    if compressed:
        nodes = nodes[_farthest_landmarks(nodes[:, :q_dim], max_landmarks)]
    q_nodes = nodes[:, :q_dim]
    w_nodes = sdf(mask_momentum(nodes, q_dim))
    safe_n = ViabilitySDF.is_safe(w_nodes, tau_max)
    if int(safe_n.sum().item()) < 4:
        return None
    n_tot = nodes.size(0)
    raw_d = torch.cdist(q_nodes, q_nodes)
    wf = w_nodes.float()
    iqr = float((torch.quantile(wf, 0.75) - torch.quantile(wf, 0.25)).clamp_min(1e-2).item())
    pos_d = raw_d[raw_d > 0.0]
    med_d = float(pos_d.median().clamp_min(1e-2).item()) if pos_d.numel() > 0 else 1.0
    node_pen = 2.0 * (med_d / iqr) * torch.relu(w_nodes - (tau_max - 0.5 * iqr))
    dmat = raw_d + node_pen.unsqueeze(0)
    if compressed:
        d_pos = raw_d.masked_fill(raw_d <= 0.0, float("inf"))
        d_lim = 2.2 * float(d_pos.min(dim=-1).values[safe_n].median().clamp_min(1e-3).item())
        knn = raw_d.masked_fill(~safe_n.unsqueeze(0), float("inf")).topk(
            min(10, n_tot), dim=-1, largest=False
        ).indices
        cand = torch.zeros(n_tot, n_tot, dtype=torch.bool, device=bank.device)
        cand.scatter_(1, knn, True)
        cand = (cand | cand.T) & safe_n.unsqueeze(0) & safe_n.unsqueeze(1)
        cand &= (raw_d > 0.0) & (raw_d <= d_lim)
    else:
        step_dq = (bank[:, 1:, :q_dim] - bank[:, :-1, :q_dim]).norm(dim=-1).median().clamp_min(1e-3) if t_len >= 2 else torch.tensor(1.0, device=bank.device)  # noqa: E501
        cand = (raw_d > 0.0) & (raw_d <= 0.65 * float(step_dq.item())) & safe_n.unsqueeze(0) & safe_n.unsqueeze(1)  # noqa: E501
    ei, ej = cand.nonzero(as_tuple=True)
    adj = torch.full((n_tot, n_tot), float("inf"), device=bank.device)
    if ei.numel() > 0:
        u_pts, v_pts = nodes[ei], nodes[ej]
        edge_len = (v_pts[:, :q_dim] - u_pts[:, :q_dim]).norm(dim=-1).clamp_min(1e-3)
        ok = torch.ones(ei.numel(), dtype=torch.bool, device=bank.device)
        t_pos = torch.full((ei.numel(),), 0.1, device=bank.device, dtype=bank.dtype)
        for _ in range(14):
            active = ok & (t_pos < 0.999)
            if not active.any():
                break
            ta = t_pos[active].unsqueeze(-1)
            pts = (1.0 - ta) * u_pts[active] + ta * v_pts[active]
            q_pts = mask_momentum(pts, q_dim)
            raw_r = sdf.raw_sdf(q_pts)
            w_pts = sdf(q_pts)
            ok[active] = ViabilitySDF.is_safe(w_pts, tau_max)
            step_t = (-raw_r / edge_len[active]).clamp(0.08, 0.35)
            t_pos[active] = t_pos[active] + step_t
        adj[ei[ok], ej[ok]] = dmat[ei[ok], ej[ok]]
    if not compressed:
        for k in range(n_tr):
            base = k * t_len
            for t in range(t_len - 1):
                u, v = base + t, base + t + 1
                if safe_n[u] and safe_n[v]:
                    adj[u, v] = dmat[u, v]
                    adj[v, u] = raw_d[v, u] + node_pen[u]
    b = z_0.size(0)
    out = torch.empty(b, num_waypoints + 1, d, device=z_0.device, dtype=z_0.dtype)
    out[:, -1] = z_goal
    d_start = torch.cdist(z_0[:, :q_dim], q_nodes).masked_fill(~safe_n.unsqueeze(0), float("inf"))
    d_goal = torch.cdist(z_goal[:, :q_dim], q_nodes).masked_fill(~safe_n.unsqueeze(0), float("inf"))
    for i in range(b):
        g = int(d_goal[i].argmin().item())
        dist_g = torch.full((n_tot,), float("inf"), device=bank.device)
        dist_g[g] = 0.0
        nxt = torch.full((n_tot,), g, dtype=torch.long, device=bank.device)
        for _ in range(n_tot):
            best_c, best_j = (adj + dist_g.unsqueeze(0)).min(dim=1)
            upd = best_c < dist_g
            if not upd.any():
                break
            dist_g = torch.where(upd, best_c, dist_g)
            nxt = torch.where(upd, best_j, nxt)
        u = int(d_start[i].argmin().item())
        path = [u]
        while u != g and len(path) < n_tot and bool(torch.isfinite(dist_g[u]).item()):
            u = int(nxt[u].item())
            path.append(u)
        if len(path) < 2:
            return None
        idxs = [
            path[min(len(path) - 1, (m + 1) * len(path) // (num_waypoints + 1))]
            for m in range(num_waypoints)
        ]
        out[i, :num_waypoints] = nodes[idxs]
    return out
