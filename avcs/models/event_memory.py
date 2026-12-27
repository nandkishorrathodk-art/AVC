"""StreamForest-inspired Persistent Event Memory Forest (PEMF) + FSTW.

Upgrades flat 16-step sliding memory (``RollingKVMemory``) into bounded
long-horizon streaming event memory:
- **FSTW (Fine-grained Spatiotemporal Window):** retains the latest ``window_size``
  observations verbatim for crisp local transition tracking.
- **PEMF (Persistent Event Memory Forest):** archives evicted observations into
  a bounded tree/bank of merged event clusters using cosine similarity minus a
  temporal-distance merge penalty. Identical static desktop states collapse into
  one node, while distinct app switches and dialogs remain retrievable hundreds
  of steps later in strict ``O(window_size + max_events)`` memory.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F


@dataclass
class EventNode:
    """One hierarchical event summary persisted beyond the short-term FSTW window."""

    node_id: int
    embed: torch.Tensor          # 1D float32 summary vector (D,)
    action_idx: int
    first_step: int
    last_step: int
    count: int = 1
    peak_diff: float = 0.0
    children_ids: List[int] = field(default_factory=list)

    def similarity(self, other_embed: torch.Tensor, step_idx: int, *, time_penalty: float) -> float:
        cos = float(F.cosine_similarity(self.embed.unsqueeze(0), other_embed.unsqueeze(0)).item())
        dist_penalty = time_penalty * max(0, step_idx - self.last_step)
        return cos - dist_penalty


class EventMemoryForest:
    """Bounded dual-tier streaming memory (FSTW + PEMF) for long desktop episodes."""

    def __init__(
        self,
        *,
        window_size: int = 16,
        max_events: int = 32,
        merge_threshold: float = 0.88,
        time_penalty: float = 0.002,
    ) -> None:
        if window_size < 1:
            raise ValueError("window_size must be >= 1")
        if max_events < 2:
            raise ValueError("max_events must be >= 2")
        self.window_size = int(window_size)
        self.max_events = int(max_events)
        self.merge_threshold = float(merge_threshold)
        self.time_penalty = float(time_penalty)

        self.fstw: List[Tuple[int, torch.Tensor, int, float]] = []  # (step, embed, action_idx, diff)
        self.events: List[EventNode] = []
        self._next_node_id = 1
        self._step_counter = 0

    def reset(self) -> None:
        self.fstw.clear()
        self.events.clear()
        self._next_node_id = 1
        self._step_counter = 0

    def _archive_to_forest(self, step: int, embed: torch.Tensor, action_idx: int, diff: float) -> None:
        # L2-normalize before weighted centroid averaging so outlier norms never dominate.
        norm_embed = F.normalize(embed.unsqueeze(0), dim=-1, eps=1e-8).squeeze(0)
        # Try merging with the most recent similar event first (collapses static idle stretches).
        best_idx = -1
        best_score = self.merge_threshold
        for i in range(len(self.events) - 1, -1, -1):
            sc = self.events[i].similarity(norm_embed, step, time_penalty=self.time_penalty)
            if sc >= best_score:
                best_score = sc
                best_idx = i
        if best_idx >= 0:
            node = self.events[best_idx]
            w_old = float(node.count)
            merged = (node.embed * w_old + norm_embed) / (w_old + 1.0)
            node.embed = F.normalize(merged.unsqueeze(0), dim=-1, eps=1e-8).squeeze(0)
            node.action_idx = int(action_idx)  # keep most-recent action_idx consistently
            node.last_step = max(node.last_step, step)
            node.count += 1
            node.peak_diff = max(node.peak_diff, diff)
            return

        new_node = EventNode(
            node_id=self._next_node_id,
            embed=norm_embed.clone(),
            action_idx=int(action_idx),
            first_step=step,
            last_step=step,
            count=1,
            peak_diff=diff,
        )
        self._next_node_id += 1
        self.events.append(new_node)

        # Enforce strict O(max_events) cap by merging the closest adjacent pair.
        while len(self.events) > self.max_events:
            pair_idx = 0
            pair_score = -1e9
            for i in range(len(self.events) - 1):
                a, b = self.events[i], self.events[i + 1]
                sc = a.similarity(b.embed, b.last_step, time_penalty=self.time_penalty * 0.5)
                if sc > pair_score:
                    pair_score = sc
                    pair_idx = i
            left = self.events[pair_idx]
            right = self.events.pop(pair_idx + 1)
            total = left.count + right.count
            merged_emb = (left.embed * left.count + right.embed * right.count) / float(total)
            merged_emb = F.normalize(merged_emb.unsqueeze(0), dim=-1, eps=1e-8).squeeze(0)
            self.events[pair_idx] = EventNode(
                node_id=self._next_node_id,
                embed=merged_emb,
                action_idx=right.action_idx,
                first_step=min(left.first_step, right.first_step),
                last_step=max(left.last_step, right.last_step),
                count=total,
                peak_diff=max(left.peak_diff, right.peak_diff),
                children_ids=[left.node_id, right.node_id],
            )
            self._next_node_id += 1

    def push(self, embed: torch.Tensor, *, action_idx: int = 8, frame_diff: float = 0.0) -> None:
        """Append one observation summary into FSTW, archiving evicted entries into PEMF."""
        vec = embed.detach().float().reshape(-1).cpu()
        if vec.numel() == 0:
            raise ValueError("EventMemoryForest.push received empty embedding")
        if not torch.isfinite(vec).all():
            raise ValueError("EventMemoryForest.push received non-finite embedding")
        if self.fstw and vec.shape[0] != self.fstw[-1][1].shape[0]:
            raise ValueError(
                f"EventMemoryForest.push dimension mismatch: {vec.shape[0]} vs {self.fstw[-1][1].shape[0]}"
            )
        if not self.fstw and self.events and vec.shape[0] != self.events[-1].embed.shape[0]:
            raise ValueError(
                f"EventMemoryForest.push dimension mismatch: {vec.shape[0]} vs {self.events[-1].embed.shape[0]}"
            )
        self._step_counter += 1
        self.fstw.append((self._step_counter, vec, int(action_idx), float(frame_diff)))
        while len(self.fstw) > self.window_size:
            ev_step, ev_vec, ev_act, ev_diff = self.fstw.pop(0)
            self._archive_to_forest(ev_step, ev_vec, ev_act, ev_diff)

    def retrieve(self, query_embed: torch.Tensor, *, top_k: int = 8) -> List[Dict[str, object]]:
        """Retrieve the most relevant historical event nodes from PEMF."""
        if not self.events or top_k <= 0:
            return []
        q = query_embed.detach().float().reshape(1, -1).cpu()
        if q.numel() == 0 or not torch.isfinite(q).all():
            raise ValueError("EventMemoryForest.retrieve received empty or non-finite query")
        expected_dim = self.events[0].embed.shape[0]
        if q.shape[1] != expected_dim:
            raise ValueError(f"EventMemoryForest.retrieve dimension mismatch: {q.shape[1]} vs {expected_dim}")
        scored = []
        for node in self.events:
            sim = float(F.cosine_similarity(q, node.embed.unsqueeze(0)).item())
            scored.append((sim, node))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        out: List[Dict[str, object]] = []
        for sim, node in scored[:top_k]:
            out.append({
                "node_id": node.node_id,
                "score": round(sim, 4),
                "action_idx": node.action_idx,
                "first_step": node.first_step,
                "last_step": node.last_step,
                "count": node.count,
                "peak_diff": round(node.peak_diff, 4),
                "embed": node.embed.clone(),
            })
        return out

    def stats(self) -> Dict[str, int]:
        return {
            "total_steps_seen": self._step_counter,
            "fstw_len": len(self.fstw),
            "pemf_nodes": len(self.events),
            "max_events": self.max_events,
        }


__all__ = ["EventMemoryForest", "EventNode"]
