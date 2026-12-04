"""Flash-style streaming causal SDPA for GLM MTP (single-card, NPU-safe).

Ported from v10's sequence_parallel._StreamingSDPAFn (code_128k_fix /
sp_dev lineage, battle-tested on Ascend: defeats the graph-retention floor
that killed launches 13-19). Adaptations for this port:

- causal mask is GENERATED per (q-chunk, kv-chunk) block -- no
  materialize_dense_mask dependency (that is Ulysses-SP specific);
- query chunks attend only to their causal kv prefix (kv[:e]);
- bwd writes dq/dk/dv gradients in bf16 directly (block-fp32 accumulate),
  matching the bf16 reduce of this training line;
- block sizes tuned for 128k on a 61GB die: Q_CHUNK x KV_CHUNK score
  blocks stay ~0.5-1GB fp32.

Numerical contract: same as F.scaled_dot_product_attention(..., is_causal)
up to fp32 online-softmax tolerance (verified by sp_verify_chunkattn.py
grad + fwd tests).
"""

from __future__ import annotations

import torch

_Q_CHUNK = 1024
_KV_CHUNK = 2048


def _causal_block_mask(q_start: int, q_stop: int, kv_start: int, kv_stop: int, device):
    """bool [q, kv]: True where the position is VISIBLE (global pos q >= kv)."""
    qi = torch.arange(q_start, q_stop, device=device).view(-1, 1)
    kj = torch.arange(kv_start, kv_stop, device=device).view(1, -1)
    return kj <= qi


def _streaming_causal_core(q, k, v, scaling, q_chunk, kv_chunk):
    """fwd: returns (out, lse). q/k/v [B,H,S,D]; causal; online softmax."""
    B, H, S, D = q.shape
    Dv = v.shape[-1]
    outs, lses = [], []
    for s in range(0, S, q_chunk):
        e = min(s + q_chunk, S)
        qc = q[:, :, s:e, :]
        m_run = l_run = acc = None
        for ks in range(0, e, kv_chunk):
            ke = min(ks + kv_chunk, e)
            sc = torch.matmul(qc, k[:, :, ks:ke, :].transpose(-1, -2)).float() * scaling
            visible = _causal_block_mask(s, e, ks, ke, q.device)
            sc = sc.masked_fill(~visible.view(1, 1, e - s, ke - ks), float("-inf"))
            m_blk = sc.amax(dim=-1, keepdim=True)
            if m_run is None:
                m_run = m_blk.clamp(min=-1e30)
                p = torch.exp(sc - m_run)
                l_run = p.sum(dim=-1, keepdim=True)
                acc = torch.matmul(p.to(v.dtype), v[:, :, ks:ke, :]).float()
            else:
                m_new = torch.maximum(m_run, m_blk)
                alpha = torch.exp(m_run - m_new)
                p = torch.exp(sc - m_new)
                l_run = l_run * alpha + p.sum(dim=-1, keepdim=True)
                acc = acc * alpha + torch.matmul(p.to(v.dtype), v[:, :, ks:ke, :]).float()
                m_run = m_new
        l_safe = l_run.clamp(min=1e-20)
        outs.append((acc / l_safe).to(q.dtype))
        lses.append((m_run + torch.log(l_safe)).float())
    return torch.cat(outs, dim=2), torch.cat(lses, dim=2)


class StreamingCausalSDPA(torch.autograd.Function):
    """Explicit autograd boundary: saves q/k/v/out/lse only; bwd recomputes
    scores block by block. The [H,q,kv] score/prob tensors are never kept."""

    @staticmethod
    def forward(ctx, q, k, v, scaling, q_chunk, kv_chunk):
        out, lse = _streaming_causal_core(q, k, v, scaling, q_chunk, kv_chunk)
        ctx.save_for_backward(q, k, v, out, lse)
        ctx.scaling = scaling
        ctx.q_chunk = q_chunk
        ctx.kv_chunk = kv_chunk
        return out

    @staticmethod
    def backward(ctx, dout):
        q, k, v, out, lse = ctx.saved_tensors
        scaling, q_chunk, kv_chunk = ctx.scaling, ctx.q_chunk, ctx.kv_chunk
        B, H, S, D = q.shape
        # KV-outer loop: dk/dv accumulate in fp32 per kv block and are cast
        # ONCE (bf16 block-wise += was the dk 2.5e-2 rel-diff source); dq
        # keeps one fp32 buffer (8.6GB at 128k -- fits the bwd budget).
        dq = torch.zeros(q.shape, dtype=torch.float32, device=q.device)
        dk = torch.empty_like(k)
        dv = torch.empty_like(v)
        for ks in range(0, S, kv_chunk):
            ke = min(ks + kv_chunk, S)
            kc = k[:, :, ks:ke, :].float()
            vc = v[:, :, ks:ke, :].float()
            dk_c = torch.zeros(kc.shape, dtype=torch.float32, device=q.device)
            dv_c = torch.zeros(vc.shape, dtype=torch.float32, device=q.device)
            for s in range(0, S, q_chunk):
                e = min(s + q_chunk, S)
                if e <= ks:
                    continue  # q block entirely before this kv block
                qc = q[:, :, s:e, :].float()
                do = dout[:, :, s:e, :].float()
                oc = out[:, :, s:e, :].float()
                delta = (do * oc).sum(dim=-1, keepdim=True)
                lse_c = lse[:, :, s:e, :]
                sc = torch.matmul(qc, kc.transpose(-1, -2)) * scaling
                visible = _causal_block_mask(s, e, ks, ke, q.device)
                sc = sc.masked_fill(~visible.view(1, 1, e - s, ke - ks), float("-inf"))
                p = torch.exp(sc - lse_c)
                dv_c += torch.matmul(p.transpose(-1, -2), do)
                dp = torch.matmul(do, vc.transpose(-1, -2))
                ds = p * (dp - delta)
                dq[:, :, s:e, :] += torch.matmul(ds, kc) * scaling
                dk_c += torch.matmul(ds.transpose(-1, -2), qc) * scaling
            dk[:, :, ks:ke, :] = dk_c.to(k.dtype)
            dv[:, :, ks:ke, :] = dv_c.to(v.dtype)
        return dq.to(q.dtype), dk, dv, None, None, None


def streaming_causal_attention(q, k, v, scale, seq_len):
    """Drop-in for F.scaled_dot_product_attention(q,k,v,is_causal=True).
    Short sequences fall back to plain SDPA (cheaper, exact same math)."""
    if seq_len <= 8192:
        return torch.nn.functional.scaled_dot_product_attention(
            q, k, v, is_causal=seq_len > 1, scale=scale
        )
    return StreamingCausalSDPA.apply(q, k, v, scale, _Q_CHUNK, _KV_CHUNK)
