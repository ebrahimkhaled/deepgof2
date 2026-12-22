"""direct_network.py -- the direct network: a set network that reads the responses.

The option cfg["zero"] of EqNet is a list of input blocks that are set to 0 before the network reads them:
  tok    both channels of every covariate token (standardised x_ij and the binary-column flag); the column mask stays
  resid  the row-feature columns 11..16: the 5 Pearson residuals and the randomized quantile residual
  sets   the 6 set features (log n, one-hot K, p / 15)

DeepSets and SetTransformerISAB (slots layout, 34 row columns) are not used in the paper. EqNet reads the data set as a grid
of rows x covariates and is invariant to the order of the rows and to the order of the covariates, so it needs no
slots and takes any p up to the padding width.

EqNet
  tokens   per (row i, covariate j): standardised x_ij and a binary-column flag; per row: the 22 non-covariate
           columns (fitted x'b, fitted probabilities, one-hot y, Pearson residuals, quantile residual, category mask)
  layers   exchangeable layers over the grid (Hartford et al. 2018, "Deep models of interactions across sets"): each
           token is mixed with its row mean (over covariates), its column mean (over rows) and the grand mean, then
           ReLU; after the first layer a residual connection. Padded columns (j >= p) are zeroed and left out of
           every mean, so batches may mix p.
  pooling  per covariate over rows: the mean, and the sum / sqrt(n) of a linear map of the tokens; then over
           covariates: max and mean (masked)
  head     MLP on [pooled, set features (log n, one-hot K, p / 15)] to one score; a large score means misfit
No LayerNorm or softmax on the main path. Activations at n = 800, p = 15, hidden 32: about 10 MB per data set in
bf16 during training, so 32 sets at n = 800 hold about 0.3 GB.
"""
import math
import torch
from torch import nn

from data_files import D_ROW, D_RTOK, D_TOK

# Row-feature columns (data_files.feats): x'b standardised 0, fitted probabilities 1-5, one-hot y 6-10, Pearson
# residuals 11-15, quantile residual 16, category mask 17-21.
RESID_COLS = slice(11, 17)
ZERO_BLOCKS = ("tok", "resid", "sets")


class DeepSets(nn.Module):
    def __init__(self, d_row=D_ROW, d_set=4, hidden=64):
        super().__init__()
        self.phi = nn.Sequential(nn.Linear(d_row, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU())
        self.rho = nn.Sequential(nn.Linear(2 * hidden + d_set, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, 1))

    def forward(self, rows, sets):
        h = self.phi(rows)
        pooled = torch.cat([h.mean(dim=1), h.amax(dim=1)], dim=-1)
        return self.rho(torch.cat([pooled, sets], dim=-1)).squeeze(-1)


class MAB(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.att = nn.MultiheadAttention(d, heads, batch_first=True)
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, d))

    def forward(self, q, k):
        h = self.ln1(q + self.att(q, k, k, need_weights=False)[0])
        return self.ln2(h + self.ff(h))


class ISAB(nn.Module):
    def __init__(self, d, heads, m):
        super().__init__()
        self.ind = nn.Parameter(torch.randn(1, m, d) * 0.1)
        self.mab1, self.mab2 = MAB(d, heads), MAB(d, heads)

    def forward(self, x):
        h = self.mab1(self.ind.expand(x.shape[0], -1, -1), x)
        return self.mab2(x, h)


class SetTransformerISAB(nn.Module):
    def __init__(self, d_row=D_ROW, d_set=4, hidden=64, heads=4, m=16):
        super().__init__()
        self.emb = nn.Sequential(nn.Linear(d_row, hidden), nn.ReLU(), nn.Linear(hidden, hidden))
        self.isab1, self.isab2 = ISAB(hidden, heads, m), ISAB(hidden, heads, m)
        self.seed = nn.Parameter(torch.randn(1, 1, hidden) * 0.1)
        self.pma = MAB(hidden, heads)
        self.rho = nn.Sequential(nn.Linear(hidden + d_set, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, rows, sets):
        h = self.isab2(self.isab1(self.emb(rows)))
        pooled = self.pma(self.seed.expand(rows.shape[0], -1, -1), h).squeeze(1)
        return self.rho(torch.cat([pooled, sets], dim=-1)).squeeze(-1)


def masked_mean(h, m, dim):
    """Mean of h over dim, counting only entries where m = 1 (m broadcasts against h)."""
    return (h * m).sum(dim, keepdim=True) / m.sum(dim, keepdim=True).clamp(min=1.0)


class ExLayer(nn.Module):
    """One exchangeable layer: token, row mean, column mean and grand mean, each through its own linear map."""

    def __init__(self, d_in, d_out):
        super().__init__()
        self.a = nn.Linear(d_in, d_out)
        self.r = nn.Linear(d_in, d_out, bias=False)
        self.c = nn.Linear(d_in, d_out, bias=False)
        self.g = nn.Linear(d_in, d_out, bias=False)

    def forward(self, h, m):
        # h (B, n, P, d); m (B, 1, P, 1) column mask
        row = masked_mean(h, m, 2)                  # (B, n, 1, d) mean over the real covariates
        col = h.mean(1, keepdim=True)               # (B, 1, P, d) mean over rows
        grand = masked_mean(col, m, 2)              # (B, 1, 1, d)
        return (self.a(h) + self.r(row) + self.c(col) + self.g(grand)) * m


class RowAttention(nn.Module):
    """Attention among the rows (attn = 1, not used in the paper): each row token is the mean of the row's covariate tokens, the n
    row tokens go through an ISAB (Lee et al. 2019; 16 inducing points), and the result is added to every token of the
    row through a gate that starts at 0, so training starts from the plain EqNet. Rows can then be compared with rows
    of similar fitted values, residuals or covariates, as Hosmer-Lemeshow groups and le Cessie-van Houwelingen smooths.
    Invariant to the order of the rows (ISAB is permutation-equivariant) and of the covariates (the row mean is
    symmetric); padded columns are left out of the mean and zeroed by the mask."""

    def __init__(self, d, heads=4, m=16):
        super().__init__()
        self.isab = ISAB(d, heads, m)
        self.gate = nn.Parameter(torch.zeros(1))

    def forward(self, h, m):
        r = masked_mean(h, m, 2).squeeze(2)                       # (B, n, d)
        return h + self.gate * self.isab(r)[:, :, None, :] * m


class ColAttention(nn.Module):
    """Attention among the rows of each covariate column (attn = 2, not used in the paper): every column is a set of n row tokens
    that goes through an ISAB with the same weights for every column; gate and invariances as RowAttention. About
    four times the cost of the plain EqNet per data set on the local GPU."""

    def __init__(self, d, heads=4, m=16):
        super().__init__()
        self.isab = ISAB(d, heads, m)
        self.gate = nn.Parameter(torch.zeros(1))

    def forward(self, h, m):
        B, n, P, d = h.shape
        x = h.permute(0, 2, 1, 3).reshape(B * P, n, d)
        y = self.isab(x).reshape(B, P, n, d).permute(0, 2, 1, 3)
        return h + self.gate * y * m


class EqNet(nn.Module):
    def __init__(self, d_tok=D_TOK, d_rtok=D_RTOK, d_set=6, hidden=32, layers=3, head=64, attn=0, zero=()):
        super().__init__()
        bad = [z for z in zero if z not in ZERO_BLOCKS]
        if bad:
            raise ValueError(f"unknown input block(s) to zero: {bad}")
        self.zero = tuple(zero)                                   # a plain attribute: it does not enter the state dict
        self.tok_in = ExLayer(d_tok, hidden)
        self.row_in = nn.Linear(d_rtok, hidden, bias=False)       # row columns, the same for every covariate
        self.rowmean_in = nn.Linear(d_rtok, hidden, bias=False)   # their mean over rows
        self.layers = nn.ModuleList([ExLayer(hidden, hidden) for _ in range(layers - 1)])
        self.lin = nn.Linear(hidden, hidden, bias=False)          # signed channels for the sum / sqrt(n) pool
        self.rho = nn.Sequential(nn.Linear(4 * hidden + d_set, head), nn.ReLU(), nn.Linear(head, head), nn.ReLU(),
                                 nn.Linear(head, 1))
        # made last, so that without attention the start weights are those of the network without it at the same seed
        att = {1: RowAttention, 2: ColAttention}.get(attn)
        self.att = att(hidden) if att else None

    def forward(self, tok, rowf, cmask, sets):
        # tok (B, n, P, 2); rowf (B, n, 22); cmask (B, P) 1 for real columns; sets (B, d_set)
        if self.zero:
            if "tok" in self.zero:
                tok = torch.zeros_like(tok)
            if "resid" in self.zero:
                rowf = rowf.clone()
                rowf[..., RESID_COLS] = 0.0
            if "sets" in self.zero:
                sets = torch.zeros_like(sets)
        n = tok.shape[1]
        m = cmask[:, None, :, None]
        r = self.row_in(rowf)[:, :, None, :] + self.rowmean_in(rowf.mean(1))[:, None, None, :]
        h = torch.relu(self.tok_in(tok, m) + r * m)
        if self.att is not None:
            h = self.att(h, m)
        for L in self.layers:
            h = torch.relu(h + L(h, m))
        mean_c = h.mean(1)                                        # (B, P, d)
        sum_c = self.lin(h).sum(1) / math.sqrt(n)                 # (B, P, d)
        c = torch.cat([mean_c, sum_c], -1)                        # (B, P, 2d)
        cm = cmask[:, :, None]
        cmax = c.masked_fill(cm == 0, float("-inf")).amax(1)
        cmean = (c * cm).sum(1) / cm.sum(1).clamp(min=1.0)
        return self.rho(torch.cat([cmax, cmean, sets], -1)).squeeze(-1)


def build(cfg):
    d_set = 1 + len(cfg["kset"]) + (1 if cfg.get("with_p") else 0)
    if cfg.get("zero") and cfg["arch"] != "eqnet":
        raise ValueError("input ablations exist for the EqNet only")
    if cfg["arch"] == "deepsets":
        return DeepSets(d_set=d_set, hidden=cfg["hidden"])
    if cfg["arch"] == "isab":
        return SetTransformerISAB(d_set=d_set, hidden=cfg["hidden"])
    if cfg["arch"] == "eqnet":
        return EqNet(d_set=d_set, hidden=cfg["hidden"], layers=cfg.get("layers", 3), head=cfg.get("head", 64),
                     attn=cfg.get("attn", 0), zero=cfg.get("zero") or ())
    raise ValueError(cfg["arch"])


def layout_of(cfg):
    return "tokens" if cfg["arch"] == "eqnet" else "slots"


def forward(model, cfg, inputs):
    """inputs = the tuple returned by data_files.feats for the model's layout."""
    if layout_of(cfg) == "tokens":
        tok, rowf, cm, sets = inputs
        return model(tok, rowf, cm, sets)
    rows, sets = inputs
    return model(rows, sets)
