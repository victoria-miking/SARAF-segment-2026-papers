"""SARAF-initialized shared predictor; all fusion precedes one output decoder."""
import copy
import math
import torch
from torch import nn
from torch.nn import functional as F


def patches(x, count=12):
    # x: B,C,L. Preserve contiguous time order, never pool across feature axes.
    assert x.shape[-1] % count == 0
    return x.unfold(-1, x.shape[-1] // count, x.shape[-1] // count)


def descriptor(x):
    # x: B,C,L. Candidate keys are exclusively observed history features.
    p = patches(x - x[..., -1:], 12)
    return torch.cat((p.mean(-1), p.std(-1, unbiased=False),
                      p[..., -1] - p[..., 0], x[..., -1:],
                      x.mean(-1, keepdim=True), x.std(-1, keepdim=True, unbiased=False)), -1)


class SegmentInteraction(nn.Module):
    """A[B,target,receiver-quarter,source,historical-patch], 4 x 12 time positions."""
    def __init__(self, channels, length, width=32):
        super().__init__()
        assert length % 12 == 0
        self.channels, self.length, self.width = channels, length, width
        self.embed = nn.Linear(length // 12, width)
        self.channel = nn.Parameter(torch.randn(channels, width) * .02)
        self.position = nn.Parameter(torch.randn(12, width) * .02)
        self.norm = nn.LayerNorm(width)
        self.q = nn.Linear(width, width, bias=False)
        self.k = nn.Linear(width, width, bias=False)
        self.v = nn.Linear(width, width, bias=False)
        self.out = nn.Linear(width, length // 4, bias=False)
        nn.init.zeros_(self.out.weight)

    def forward(self, history, return_weights=False):
        b, c, length = history.shape
        z = self.norm(self.embed(patches(history)) + self.channel[None, :, None]
                      + self.position[None, None])
        # Each target has four receiving locations, each source twelve real time patches.
        q = self.q(z.reshape(b, c, 4, 3, self.width).mean(3)).flatten(1, 2)
        k, v = self.k(z).flatten(1, 2), self.v(z).flatten(1, 2)
        context = F.scaled_dot_product_attention(q[:, None], k[:, None], v[:, None])[:, 0]
        context = context.reshape(b, c, 4, self.width)
        refined = history + self.out(context).flatten(2)
        weights = None
        if return_weights:
            weights = (q @ k.transpose(-1, -2) / math.sqrt(self.width)).softmax(-1)
            weights = weights.reshape(b, c, 4, c, 12)
        return refined, context.mean(2), weights


class PairComposition(nn.Module):
    """Select paired future blocks using observed query state and paired history/future."""
    def __init__(self, horizon, width=32):
        super().__init__()
        assert horizon % 4 == 0
        self.horizon = horizon
        self.query = nn.Linear(39, width)
        self.history_key = nn.Linear(39, width)
        self.future_key = nn.Linear(horizon, width)
        self.block = nn.Parameter(torch.randn(4, width) * .02)
        self.score = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, 1))

    def forward(self, x, context, candidate):
        hist, future, similarity, valid = candidate
        q = self.query(descriptor(x)) + context
        key = self.history_key(hist) + self.future_key(future)
        features = torch.tanh(q[:, :, None, None] - key[:, :, None] + self.block[None, None, :, None])
        scores = self.score(features).squeeze(-1) + similarity[:, :, None]
        scores = scores.masked_fill(~valid[:, :, None], -1e4)
        weights = scores.softmax(-1) * valid[:, :, None]
        weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-8)
        b, c, k, h = future.shape
        future_blocks = future.reshape(b, c, k, 4, h // 4)
        mixed = torch.einsum('bcgk,bckgp->bcgp', weights, future_blocks).flatten(2)
        return mixed, weights


class UnifiedMapping(nn.Module):
    def __init__(self, saraf, interaction=False, candidate_k=0, rank=None):
        super().__init__()
        self.length, self.horizon = saraf.seq_len, saraf.pred_len
        self.candidate_k, self.rank = candidate_k, rank
        self.interaction_on = interaction
        # These are the *used* trained SARAF mappings, not its unused gates.
        self.history_map = copy.deepcopy(saraf.linear_x)
        self.retrieval_map = copy.deepcopy(saraf.retrieval_pred[0])
        self.decoder = copy.deepcopy(saraf.linear_pred_2)
        assert self.retrieval_map.in_features == self.horizon
        self.interaction = SegmentInteraction(saraf.channels, self.length)
        self.composition = PairComposition(self.horizon)
        # New columns of the shared input-to-latent mapping start at zero.
        self.pair_columns = nn.Linear(self.horizon, self.horizon, bias=False)
        nn.init.zeros_(self.pair_columns.weight)
        t = (torch.arange(self.horizon).float() + .5) / self.horizon
        basis = torch.cos(math.pi * t[:, None] * torch.arange(8)[None])
        basis[:, 1:] *= math.sqrt(2)
        self.register_buffer('dct8', basis)
        self.requires_grad_(True)
        if not interaction:
            self.interaction.requires_grad_(False)
        if not candidate_k:
            self.composition.requires_grad_(False)
            self.pair_columns.requires_grad_(False)

    def inherited_parameters(self):
        return list(self.history_map.parameters()) + list(self.retrieval_map.parameters()) + list(self.decoder.parameters())

    def new_parameters(self):
        return [p for m in (self.interaction, self.composition, self.pair_columns) for p in m.parameters() if p.requires_grad]

    def forward(self, x, retrieval, candidate=None, return_aux=False):
        offset = x[:, -1:].detach()
        history = (x - offset).transpose(1, 2)
        refined, ctx, attention = history, history.new_zeros(history.shape[:2] + (32,)), None
        if self.interaction_on:
            refined, ctx, attention = self.interaction(history, return_aux)
        # Algebraically one shared affine input map [0.5 W_x | 0.5 W_r | W_pair].
        latent = .5 * self.history_map(refined) + .5 * self.retrieval_map(retrieval.transpose(1, 2))
        pair_weights = None
        if self.candidate_k:
            ch, cy, score, valid = (v[:, :, :self.candidate_k] for v in candidate)
            if self.rank == 8:
                cy = ((cy @ self.dct8) / self.horizon) @ self.dct8.T
            mixed, pair_weights = self.composition(x.transpose(1, 2), ctx, (ch, cy, score, valid))
            latent = latent + self.pair_columns(mixed)
        pred = self.decoder(latent).transpose(1, 2) + offset
        if return_aux:
            return pred, {'interaction': attention, 'pair_weights': pair_weights}
        return pred


class CandidateBank:
    """Train-only paired library, exact centered-history Pearson retrieval, stride 4."""
    def __init__(self, train, horizon, max_k=16):
        self.length, self.horizon, self.max_k = train.seq_len, horizon, max_k
        self.z = torch.as_tensor(train.data_x, dtype=torch.float32, device='cuda')
        self.starts = torch.arange(0, len(train), 4, device='cuda')
        assert len(self.starts) >= max_k
        self.ids, self.scores, self.valid, self.stats = {}, {}, {}, {}
        desc = []
        for s in self.starts.split(128):
            x = self.z[s[:, None] + torch.arange(self.length, device='cuda')].transpose(1, 2)
            desc.append(descriptor(x))
        self.desc = torch.cat(desc)

    @torch.no_grad()
    def prepare(self, dataset, split, offset):
        n, c = len(dataset), self.z.shape[1]
        ids = torch.zeros(n, c, self.max_k, dtype=torch.int32, device='cuda')
        scores = torch.full((n, c, self.max_k), -2., device='cuda')
        query = torch.as_tensor(dataset.data_x, dtype=torch.float32, device='cuda')
        qw = query.unfold(0, self.length, 1)[:n]
        bw = self.z.unfold(0, self.length, 4)[:len(self.starts)]
        for ch in range(c):
            bank = bw[:, ch].contiguous()
            bank = F.normalize(bank - bank.mean(-1, keepdim=True), dim=-1)
            for first in range(0, n, 256):
                q = qw[first:first + 256, ch].contiguous()
                q = F.normalize(q - q.mean(-1, keepdim=True), dim=-1)
                sim = q @ bank.T
                qi = torch.arange(first, first + len(q), device='cuda') + offset
                cutoff = qi if split == 'train' else qi + self.length
                available = self.starts[None] + self.length + self.horizon <= cutoff[:, None]
                sim.masked_fill_(~available, float('-inf'))
                val, ix = sim.topk(self.max_k, dim=-1)
                ids[first:first + len(q), ch] = ix.int()
                scores[first:first + len(q), ch] = val
        valid = torch.isfinite(scores)
        cutoff = torch.arange(n, device='cuda')[:, None, None] + offset
        if split != 'train':
            cutoff = cutoff + self.length
        ends = self.starts[ids.long()] + self.length + self.horizon
        assert ((ends <= cutoff) | ~valid).all().item()
        assert (ends[valid] <= len(self.z)).all().item()
        self.ids[split], self.scores[split], self.valid[split] = ids, scores.nan_to_num(neginf=-2), valid
        self.stats[split] = {'queries': n, 'channels': c, 'valid_pairs': int(valid.sum()),
                             'no_support_fraction': float((~valid.any(-1)).float().mean()),
                             'all_labels_before_allowed_cutoff': True}
        print('BANK', split, self.stats[split], flush=True)

    def get(self, index, split):
        ids = self.ids[split][index.cuda()].long()
        channel = torch.arange(self.z.shape[1], device='cuda')[None, :, None]
        start = self.starts[ids]
        future = self.z[(start + self.length)[..., None] + torch.arange(self.horizon, device='cuda'), channel[..., None]]
        last = self.z[start + self.length - 1, channel]
        return (self.desc[ids, channel], future - last[..., None],
                self.scores[split][index.cuda()], self.valid[split][index.cuda()])
