"""network.py -- the network of the test: directions of misfit from the covariates and the fit, and their averaged Bayes factor.

Idea. Write the fitted model as eta_k(x) = theta_k - x'b, k = 1..J (J = K - 1; K = 2 is binary logistic regression).
A misfit is a change eta_k(x) -> eta_k(x) + f_k(x). For a vector of directions g(x) = (g_1..g_R), each a function of
the covariates and the fitted values, the efficient score and its information are
    U = sum_i g_i's_i      (the fit solves sum_i D_i's_i = 0, so nothing has to be subtracted)
    V = sum_i g_i'I_i g_i - C'J^-1 C,   C = sum_i D_i'I_i g_i,   J = sum_i D_i'I_i D_i,
with s_i the score of row i for (eta_1..eta_J), I_i its information (tridiagonal) and D_i = [I, -1 x_i'] the design of
the model. Under the fitted model U is close to N(0, V) whatever the covariates are; under a misfit f = sum_r c_r g_r
with c ~ N(0, I) it is close to N(0, V + V V), so the log Bayes factor of that misfit against the model is
    l(g) = U'(I + V)^-1 U / 2 - log det(I + V) / 2.
BFNet learns the directions: an exchangeable network that sees the covariates and the fitted values but NOT the
outcome proposes them, the layer above turns them into log Bayes factors, and the factors of the different places a
misfit can sit (one covariate, one pair of covariates, the whole row, all covariates at once) are averaged with
learned weights. The outcome enters only through U. A small network on the standardised statistics corrects the
average. The bootstrap supplies the p-value, so no distribution is assumed for the score.

Outcomes drawn at the fitted model. The directions and V do not depend on the outcome once the fit is given, and U is
insensitive to the fit to first order. So the score of a new outcome vector y* drawn from the fitted model needs no new
fit: U* = R'r*, with R the projected directions and r* the standardised residuals of y* at the same fit. One pass of
the direction network serves any number of such draws (feats_m(..., draws=u)); the networks then return one score for
the observed outcome and one for every draw.

Networks (cfg["arch"])
  eqnet     the direct network (direct_network.EqNet)
  bfnet     BFNet; options in BFNet.__init__; the options that the paper does not use are off by default
Inputs: a dict from feats_m (below), the same for training and scoring.

Invariances: the order of the rows (sums over rows), the order of the covariates (the direction network is equivariant,
the statistics are pooled symmetrically), location and scale of each covariate (inputs are standardised and ranked
within the data set).
"""
import math
import torch
from torch import nn

from data_files import JMAX, KMAX
from direct_network import EqNet, ExLayer

D_DTOK = 12      # functions of one covariate (and of the fitted predictor) for the direction network, see feats_m
D_DROW = 11      # fitted predictor (scaled), five fitted probabilities, category mask: nothing of the outcome


# ---------------------------------------------------------------- inputs
def midrank(X):
    """Centred mid-ranks in (-1, 1) within each column of X (B, n, P); ties share their mid-rank."""
    n = X.shape[1]
    T = X.transpose(1, 2).contiguous()
    S = torch.sort(T, dim=-1).values
    lo = torch.searchsorted(S, T, right=False)
    hi = torch.searchsorted(S, T, right=True)
    return ((lo + hi).double() / n - 1.0).transpose(1, 2)


def mirror(X, y, theta, beta, K, gen):
    """Training augmentation that leaves the model and its misfit class unchanged: every covariate is multiplied by a
    random sign (with its slope), and in half of the data sets the categories are read in the reverse order, where
    P(Y' <= k) = logistic(-theta_(K-k) + x'b). The simulated misfits carry a positive coefficient; without this step a
    network learns that sign."""
    B, n, P = X.shape
    sg = torch.where(torch.rand((B, P), generator=gen, device=X.device) < 0.5, -1.0, 1.0)
    return turn(X, y, theta, beta, K, sg, torch.rand(B, generator=gen, device=X.device) < 0.5)


def turn(X, y, theta, beta, K, sg, rev):
    """mirror with given signs sg (B, P) and given sets rev (B) whose categories are reversed."""
    X = X * sg[:, None, :].to(X.dtype); beta = beta * sg.to(beta.dtype)
    k = torch.arange(JMAX, device=X.device)[None, :]
    J = (K - 1)[:, None]
    src = (J - 1 - k).clamp(min=0)
    th_r = torch.where(k < J, -theta.gather(1, src), theta)
    theta = torch.where(rev[:, None], th_r, theta)
    beta = torch.where(rev[:, None], -beta, beta)
    y = torch.where(rev[:, None], K[:, None] + 1 - y, y)
    return X, y, theta, beta


def refit_steps(r, y, e, Z, QD, Li, l0, l1, steps):
    """Standardised residuals of drawn outcomes after some steps of Fisher scoring towards their own fit.
    r (B, J, n, R): the residuals at the fitted model; y (B, n, R): the drawn categories 0..J; e (B, n, J): the linear
    predictors theta_k - x'b (infinite for an absent cut point); QD (B, J, n, q), Li, l0, l1 as in _feats. The information
    matrix stays that of the fitted model. A step is shortened when it would bring two cut points closer than a tenth
    of their distance or move a linear predictor by more than 3."""
    B, J, n, R = r.shape
    flat = QD.reshape(B, J * n, -1)
    real = torch.isfinite(e)
    e0 = torch.where(real, e, torch.zeros_like(e))
    gap = e0[:, 0, 1:] - e0[:, 0, :-1]                                  # distances of the cut points (the same in every row)
    both = real[:, 0, 1:]
    move = torch.zeros(B, n, J, R, dtype=e.dtype, device=e.device)
    own = [(y == k).to(e.dtype) for k in range(J + 1)]
    for _ in range(steps):
        d = Li.transpose(1, 2) @ (Li @ (flat.transpose(1, 2) @ r.reshape(B, J * n, R)))                  # (B, q, R)
        D = d[:, None, :J] - (Z @ d[:, J:])[:, :, None]                                                  # (B, n, J, R)
        D = torch.where(real[..., None], D, torch.zeros_like(D))
        t = (3.0 / D.abs().amax((1, 2)).clamp(min=1e-12)).clamp(max=1.0)                                 # (B, R)
        if J > 1:
            now = gap[..., None] + move[:, 0, 1:] - move[:, 0, :-1]; loss = D[:, 0, :-1] - D[:, 0, 1:]
            lim = torch.where(both[..., None] & (loss > 0), 0.9 * now / loss.clamp(min=1e-12), torch.ones_like(loss))
            t = torch.minimum(t, lim.amin(1).clamp(0.0, 1.0))
        move = move + t[:, None, None] * D
        G = torch.where(real[..., None], torch.sigmoid(e0[..., None] + move), torch.ones_like(move))     # (B, n, J, R)
        P = sum(own[k] * ((G[:, :, k] if k < J else 1.0) - (G[:, :, k - 1] if k else 0.0)) for k in range(J + 1)).clamp(min=1e-12)
        out, last = [], None
        for k in range(J):                                              # L r = s, threshold by threshold
            g = G[:, :, k]
            s = g * (1.0 - g) * (own[k] - own[k + 1]) / P
            if k:
                s = s - l1[..., k - 1, None] * last
            last = torch.where(l0[..., k, None] > 0, s / l0[..., k, None].clamp(min=1e-30), torch.zeros_like(s))
            out.append(last)
        r = torch.stack(out, 1)
    return r


def feats_m(X, *args, **kw):
    """The inputs of _feats (below), always in full precision, also when the caller works under autocast."""
    with torch.autocast(device_type=X.device.type, enabled=False):
        return _feats(X, *args, **kw)


def _feats(X, y, theta, beta, K, p, binf, J=None, kset=(2, 3, 4, 5), eq=False, u=None, v3=False, draws=None, steps=0, lev=0):
    """Inputs of the networks for a batch of data sets with the same n (arguments as data_files.feats). J = the largest
    number of cut points in the batch (found from K when missing): arrays over the thresholds have this length.
    eq = also the inputs of the EqNet part (with u: the randomised quantile residual from these uniforms;
    without u: its conditional mean given the outcome, which needs no random numbers); v3 = that part gets the fitted
    predictor divided by its standard deviation, as in the direct network. draws = uniforms (B, n, R): also the residuals of R
    outcome vectors drawn from the fitted model with them, behind those of the observed outcome; integers 1..K are taken
    as the outcome vectors themselves. steps > 0: the residuals of the draws are taken after that many steps of Fisher
    scoring towards their own fit, which brings them closer to those of a refit (the directions and V stay).
    lev = 1: the residuals of row i of y (not those of the draws) are multiplied by sqrt(1 - h_i), h_i the mean leverage
    of the row. A fitted model has followed its outcome, so its variances are too small by about the factor 1 - h_i and
    the efficient scores of y are too large for them by the inverse of this factor.
    lev = 2: the residuals of every outcome vector, observed or drawn, are divided by the root of its dispersion
    max(1, E / (n (K - 1) - q)), E the sum of squares of its residuals behind the projection on the q parameters of the
    model; lev = 3: the same without the bound 1."""
    dev = X.device
    X = X.double(); theta = theta.double(); beta = beta.double()
    B, n, P = X.shape
    J = int(K.max()) - 1 if J is None else J
    cm = torch.arange(P, device=dev)[None, :] < p[:, None]
    sd = X.std(1, keepdim=True); sd = torch.where(sd > 0, sd, torch.ones_like(sd))
    Z = (X - X.mean(1, keepdim=True)) / sd * cm[:, None, :]
    eta = torch.bmm(X, beta[:, :, None]).squeeze(-1)
    ec = eta - eta.mean(1, keepdim=True)
    vs = ec.square().mean(1, keepdim=True)
    etas = ec / torch.sqrt(1.0 + vs)                  # bounded spread, and smooth in the slopes also at b = 0
    G = torch.sigmoid(theta[:, None, :J] - eta[:, :, None])                           # (B, n, J); 1 for an absent cut point
    zero = torch.zeros(B, n, 1, dtype=X.dtype, device=dev)
    km = torch.arange(KMAX, device=dev)[None, :] < K[:, None]                         # (B, 5) real categories
    kj = km[:, None, :J + 1]
    Pr = torch.diff(torch.cat([zero, G, zero + 1.0], -1), dim=-1)
    Pr = torch.where(kj, Pr.clamp(1e-12, 1.0), torch.zeros_like(Pr))
    inv = torch.where(kj, 1.0 / Pr.clamp(min=1e-12), torch.zeros_like(Pr))
    Yh = torch.nn.functional.one_hot(y.long() - 1, KMAX)[..., :J + 1].double()
    # score and information of every row for its J linear predictors
    dG = G * (1.0 - G)
    s = dG * (Yh[..., :J] * inv[..., :J] - Yh[..., 1:] * inv[..., 1:])                 # (B, n, J)
    a = dG ** 2 * (inv[..., :J] + inv[..., 1:])                                       # diagonal of I_i
    b = -dG[..., :J - 1] * dG[..., 1:] * inv[..., 1:J]                                # off-diagonal
    c = a.clone(); c[..., :J - 1] += b; c[..., 1:] += b                               # I_i 1
    w = c.sum(-1)                                                                     # 1'I_i 1
    # I_i = L_i L_i' with L_i lower bidiagonal (diagonal l0, below it l1), in closed form; r_i = L_i^-1 s_i, the
    # standardised residuals of the successive comparisons Y <= k against Y = k + 1 given Y <= k + 1
    real = kj[..., 1:]
    Cu = Pr @ torch.ones(J + 1, J + 1, dtype=X.dtype, device=dev).triu(); Gk, Gn, Pn = Cu[..., :J], Cu[..., 1:], Pr[..., 1:]
    rt = torch.sqrt(torch.where(real, Gk * inv[..., 1:] / Gn, torch.ones_like(Gk)))    # sqrt(G_k / (P_(k+1) G_(k+1)))
    l0 = torch.where(real, dG * Gn / Gk * rt, torch.zeros_like(Gk))                   # dG_k sqrt(G_(k+1) / (P_(k+1) G_k))
    l1 = torch.cat([-dG[..., 1:] * rt[..., :J - 1] * real[..., 1:], zero], -1)         # 0 for the last threshold
    le = y.long()[..., None] - 1 - torch.arange(J, device=dev)                        # Y - 1 - k with k from 0: <= 0, 1, more
    up = torch.where(real, Pn / Gk * rt, torch.zeros_like(rt)); rt = torch.where(real, rt, torch.zeros_like(rt))
    resid = lambda le, up, rt: torch.where(le <= 0, up, torch.where(le == 1, -rt, torch.zeros_like(rt)))
    r = resid(le, up, rt)
    # the weighted design L_i'D_i, the information of the model parameters (cut points, slopes of the standardised
    # covariates) and its Cholesky factor
    q = J + P
    v = l0 + l1
    QD = torch.zeros(B, J, n, q, dtype=X.dtype, device=dev)
    kk = torch.arange(J, device=dev)
    QD[:, kk, :, kk] = l0.permute(2, 0, 1)
    if J > 1:
        QD[:, kk[:-1], :, kk[1:]] = l1[..., :J - 1].permute(2, 0, 1)
    QD[..., J:] = -v.transpose(1, 2)[..., None] * Z[:, None]
    flat = QD.reshape(B, J * n, q)
    M = torch.bmm(flat.transpose(1, 2), flat)
    off = torch.cat([kk[None, :] >= (K - 1)[:, None], ~cm], 1).double()               # absent parameters
    d = torch.diagonal(M, dim1=1, dim2=2)
    M = M + torch.diag_embed(off + 1e-9 * d + 1e-10)
    L, info = torch.linalg.cholesky_ex(M)
    if (info > 0).any():                                                              # numerically singular design
        bad = info > 0
        L2, _ = torch.linalg.cholesky_ex(M + 1e-5 * torch.diag_embed(torch.diagonal(M, dim1=1, dim2=2) + 1e-6))
        L = torch.where(bad[:, None, None], L2, L)
    Li = torch.linalg.solve_triangular(L, torch.eye(q, dtype=X.dtype, device=dev).expand(B, q, q), upper=False)
    if lev == 1:
        h = torch.bmm(flat, Li.transpose(1, 2)).square().sum(-1).reshape(B, J, n).sum(1) / (K - 1)[:, None]
        h = torch.sqrt((1.0 - h).clamp(min=0.01))[..., None]
        r, s = r * h, s * h
    dof = n * (K - 1.0) - (K - 1.0) - p                                               # residual degrees of freedom
    disp = lambda E: (dof[:, None] / E.clamp(min=1e-6)).sqrt().clamp(max=1.0 if lev == 2 else 3.0)
    if lev > 1:
        rf = r.transpose(1, 2).reshape(B, J * n, 1)
        h = disp((rf.square().sum(1) - torch.bmm(Li, torch.bmm(flat.transpose(1, 2), rf)).square().sum(1)))[..., None]
        r, s = r * h, s * h
    X1 = torch.cat([zero + 1.0, Z], -1)                                               # (B, n, 1 + P)
    M1 = torch.bmm((X1 * w[..., None]).transpose(1, 2), X1)
    off = torch.cat([torch.zeros_like(p)[:, None].bool(), ~cm], 1).double()
    d = torch.diagonal(M1, dim1=1, dim2=2)
    Hi = torch.cholesky_inverse(torch.linalg.cholesky_ex(M1 + torch.diag_embed(off + 1e-7 * d + 1e-10))[0])
    R = midrank(X) * cm[:, None, :]
    cmx = cm.double()[:, None, :].expand(B, n, P)
    bf = binf.double()[:, None, :] * cmx
    h = 0.5 * math.pi * (R + 1.0)
    # covariate inputs of the direction network: value, rank, binary flag, value x fitted predictor, and waves of the
    # rank and of the value, so that bumps, steps and cycles are easy to build
    dtok = torch.stack([Z, R, bf, Z * etas[..., None]] + [torch.cos(k * h) * cmx for k in (1, 2, 3, 4)]
                       + [f(k * Z) * cmx for k in (2, 3) for f in (torch.sin, torch.cos)], -1)
    ns, ps = min(max(n, 100), 800), p.clamp(max=15)         # set features stay in the range of the training data
    sets = torch.cat([torch.log(ns * torch.ones(B, 1, dtype=X.dtype, device=dev)) / math.log(800.0)]
                     + [(K[:, None] == k).double() for k in kset] + [ps[:, None].double() / 15.0], -1)
    kmx = km.double()[:, None, :].expand(B, n, KMAX)
    ek = ((theta[:, None, :J] - eta[:, :, None]) / torch.sqrt(1.0 + vs)[..., None]).clamp(-4.0, 4.0)
    ek = torch.where(real, ek, torch.zeros_like(ek))                                  # the linear predictors, scaled
    tk = torch.where(real, 1.0 - 2.0 * G, torch.zeros_like(G))                        # second derivative of F over its first
    tk = l0 * tk + l1 * torch.cat([tk[..., 1:], zero], -1)
    Pr5 = torch.nn.functional.pad(Pr, (0, KMAX - 1 - J))
    out = dict(dtok=dtok.float(), drow=torch.cat([etas[..., None], Pr5, kmx], -1).float(),
               Z=Z.float(), s=s.float(), a=a.float(), b=b.float(), c=c.float(), w=w.float(), Li=Li.float(),
               l0=l0.float(), l1=l1.float(), left=torch.cat([r.transpose(1, 2)[..., None], QD], -1).float(),
               X1=X1.float(), Hi=Hi.float(), cmask=cm.float(), sets=sets.float(), ek=ek.float(), tk=tk.transpose(1, 2).float(),
               lP=torch.where(kj, torch.log(Pr.clamp(min=1e-12)), -1e30 * torch.ones_like(Pr)).float(),
               rk=torch.stack([resid(torch.arange(J + 1, device=dev) - k, up[..., k, None], rt[..., k, None]) for k in range(J)], 1).float())
    if draws is not None:
        yd = (draws[..., None] > G[:, :, None, :]).sum(-1) if draws.is_floating_point() else draws.long() - 1
        if steps:
            rd = torch.stack([resid(yd - k, up[..., k, None], rt[..., k, None]) for k in range(J)], 1)
            rd = refit_steps(rd, yd, theta[:, None, :J] - eta[:, :, None], Z, QD, Li, l0, l1, steps)
            rd = torch.cat([r.transpose(1, 2)[..., None], rd], -1).float(); v = v.float()
        else:
            up, rt, v = up.float(), rt.float(), v.float()
            rd = torch.stack([torch.cat([r[..., k, None].float(), resid(yd - k, up[..., k, None], rt[..., k, None])], -1)
                              for k in range(J)], 1)                                  # (B, J, n, 1 + R)
        if lev > 1:
            t = torch.bmm(Li.float(), torch.bmm(flat.transpose(1, 2).float(), rd.flatten(1, 2)))
            h = disp((rd.flatten(1, 2).square().sum(1) - t.square().sum(1)).double()).float(); h[:, 0] = 1.0
            rd = rd * h[:, None, None]
        out["rs"] = rd.flatten(1, 2)
        out["ss"] = (v.transpose(1, 2)[..., None] * rd).sum(1)                        # sum of the scores over the thresholds
        out["es"] = torch.bmm(out["Li"], torch.bmm(out["left"][..., 1:].flatten(1, 2).transpose(1, 2), out["rs"]))
    if eq:
        fill = lambda t: torch.nn.functional.pad(t, (0, KMAX - 1 - J))
        Yh, Pr, inv = fill(Yh), fill(Pr), fill(inv)
        pear = (Yh - Pr) * torch.sqrt(inv)
        C = torch.cat([zero, torch.cumsum(Pr, -1)], -1)
        yi = y.long()[..., None]
        lo, hi = C.gather(-1, yi - 1).squeeze(-1), C.gather(-1, yi).squeeze(-1)
        if u is not None:
            r = torch.special.ndtri((lo + u.double() * (hi - lo)).clamp(1e-10, 1 - 1e-10))
        else:
            f = lambda v: torch.exp(-0.5 * torch.special.ndtri(v.clamp(1e-10, 1 - 1e-10)) ** 2) / math.sqrt(2 * math.pi)
            r = (f(lo) - f(hi)) / (hi - lo).clamp(min=1e-10)
        e1 = ec / torch.sqrt(torch.where(vs > 0, vs * n / (n - 1), torch.ones_like(vs))) if v3 else etas
        out["tok"] = torch.stack([Z, bf], -1).float()
        out["rowf"] = torch.cat([e1[..., None], Pr, Yh, pear, r[..., None], kmx], -1).float()
    return out


# ---------------------------------------------------------------- efficient scores
# U = G's and V = G'IG - G'ID (D'ID)^-1 D'IG. V is formed as R'R, with R what remains of L'G after its projection on L'D:
# the difference of the two products loses every digit when the model explains a direction almost completely.
# U has one column per outcome vector: the observed one and, if there are any, the draws from the fitted model.
def project(Q, x):
    """Q (B, J n, M): the directions as L_i'g_i, the thresholds one below the other. Returns U (B, M, outcomes), V (B, M, M)
    and the directions after their projection, in the form of Q."""
    D = x["left"].flatten(1, 2)                                                               # (B, J n, 1 + q)
    r, D = x.get("rs", D[..., :1]), D[..., 1:]
    coef = torch.bmm(x["Li"].transpose(1, 2), torch.bmm(x["Li"], torch.bmm(D.transpose(1, 2), Q)))
    R = torch.baddbmm(Q, D, coef, alpha=-1)
    return torch.bmm(R.transpose(1, 2), r), torch.bmm(R.transpose(1, 2), R), R


def node_lr(U, R, C, w, x, sym=True):
    """The exact counterpart of log_bf for a prior on the coefficients c with finitely many points. A direction f = R c
    turns the fitted probabilities P_k(x) into P_k(x) exp(s_k'f) / sum_l P_l(x) exp(s_l'f), s_k the score of outcome k; for
    a binary outcome this adds f to the logit. The log likelihood ratio of an outcome vector is then c'U - k(c), with
    k(c) = sum_i log sum_l P_l exp(s_l'f_i), and the value returned is the log of its mean over the points c_m and -c_m
    (sym=False: over the points c_m alone).
    U (B, S, H, r, outcomes), R (B, J n, S, H, r): S places with H groups of r directions; C (H, M, r) the points; w (H, M)
    their log weights. Returns (B, S, H, outcomes)."""
    rk = x["rk"]
    B, J, n, K = rk.shape
    _, _, S, H, r = R.shape
    M = C.shape[1]
    e = torch.einsum("btik,btiq->bikq", rk, R.reshape(B, J, n, -1))                           # s_k'f for every direction
    e = torch.bmm(e.reshape(-1, H, r).transpose(0, 1), C.transpose(1, 2))                     # (H, B n K S, M)
    e = e.reshape(H, B, n, K, S * M)
    lP = x["lP"][None, ..., None]
    k = [torch.logsumexp(lP + f * e, 3).sum(2).reshape(H, B, S, M) for f in ((1.0, -1.0) if sym else (1.0,))]
    return node_mean(torch.einsum("bshrc,hmr->hbsmc", U, C), k, w)


def node_mean(t, k, w):
    """t (H, B, S, M, outcomes) = c'U, k = [k(c)] or [k(c), k(-c)], each (H, B, S, M), w (H, M) log weights: the log of the
    weighted mean of the likelihood ratios, (B, S, H, outcomes)."""
    w = torch.log_softmax(w, -1)[:, None, None, :, None] - math.log(len(k))
    z = [f * t - v[..., None] + w for f, v in zip((1.0, -1.0), k)]
    return torch.logsumexp(torch.cat(z, 3), 3).permute(1, 2, 0, 3)


def node_pairs(a, U, E, C, w, x, sym=True):
    """node_lr for directions that are the same for all thresholds: a (B, n, H R T), U (B, H R T, outcomes) and E
    (B, q, H R T) from common_parts, C (H, M, R) the points. Returns (B, T, H, outcomes)."""
    rk = x["rk"]; B, J, n, K = rk.shape
    H, M, R = C.shape; T = a.shape[-1] // (H * R)
    S = torch.einsum("bij,bjil->bil", x["l0"] + x["l1"], rk)                                  # the sum of the scores of outcome l
    D = torch.einsum("bjil,bjiq->bilq", rk, x["left"][..., 1:]).reshape(B, n * K, -1)          # s_l'D_i
    c = lambda t: torch.einsum("bihrt,hmr->bihmt", t.reshape(B, -1, H, R, T), C)
    f = c(a).flatten(2)                                                                       # (B, n, H M T)
    G = c(torch.bmm(x["Li"].transpose(1, 2), E)).flatten(2)                                   # (B, q, H M T)
    e = torch.baddbmm((S[..., None] * f[:, :, None]).reshape(B, n * K, -1), D, G, alpha=-1).reshape(B, n, K, -1)
    lP = x["lP"][..., None]
    k = [torch.logsumexp(lP + g * e, 2).sum(1).reshape(B, H, M, T).permute(1, 0, 3, 2) for g in ((1.0, -1.0) if sym else (1.0,))]
    return node_mean(torch.einsum("bhrto,hmr->hbtmo", U.reshape(B, H, R, T, -1), C), k, w)


def joint_stats(g, x):
    """Efficient scores U (B, M, outcomes), information V (B, M, M) and projections of the directions g (B, n, J, M)."""
    Q = x["l0"][..., None] * g
    if g.shape[2] > 1:
        Q = Q + x["l1"][..., None] * torch.cat([g[:, :, 1:], torch.zeros_like(g[:, :, :1])], 2)
    return project(Q.transpose(1, 2).flatten(1, 2), x)


def common_parts(a, x):
    """a (B, n, M): directions that are the same for all thresholds. Takes out their weighted regression on the intercept
    and the covariates, which the model contains, and returns the rest, U (B, M, outcomes) and E (B, q, M); V = a'wa - E'E."""
    X1 = x["X1"]
    a = torch.baddbmm(a, X1, torch.bmm(x["Hi"], torch.bmm((X1 * x["w"][..., None]).transpose(1, 2), a)), alpha=-1)
    W = torch.cat([x["c"], -x["w"][..., None] * x["Z"]], -1)                                  # (B, n, q)
    E = torch.bmm(x["Li"], torch.bmm(W.transpose(1, 2), a))
    if "ss" not in x:
        return a, torch.bmm(a.transpose(1, 2), x["s"].sum(-1, keepdim=True)), E
    return a, torch.baddbmm(torch.bmm(E.transpose(1, 2), x["es"]), a.transpose(1, 2), x["ss"], beta=-1), E   # a's - E'e


def pair_stats(A, x, R, parts=False, of=2):
    """Efficient scores of the pair directions a_r(x_j) a_r(x_l), j < l, common to all thresholds. A (B, n, P, H R): H
    groups of R factors. Returns U (B, pairs, H, R, outcomes), V (B, pairs, H, R, R), pair mask (B, pairs); with parts the
    values of common_parts for node_pairs and the mask. of = 3: products of three different covariates."""
    B, n, P, Q = A.shape
    H = Q // R
    idx = torch.triu_indices(P, P, 1, device=A.device) if of == 2 else torch.combinations(torch.arange(P, device=A.device), of).t()
    T = idx.shape[1]; cm = x["cmask"]
    pick = lambda i: torch.nn.functional.one_hot(i, P).to(A.dtype).t()         # A @ pick(i) = A[..., i], with a fast gradient
    A = A.transpose(2, 3)                                                                     # (B, n, Q, P)
    q, pm = A @ pick(idx[0]), cm[:, idx[0]]
    for i in idx[1:]:
        q, pm = q * (A @ pick(i)), pm * cm[:, i]
    a, U, E = common_parts(q.flatten(2), x)
    if parts:
        return a, U, E, pm
    per = lambda t: t.reshape(B, -1, H, R, T).permute(0, 4, 2, 3, 1).flatten(0, 2)            # (B pairs H, R, rows)
    a, E = per(a), per(E)
    w = x["w"][:, None, None, None].expand(-1, T, H, 1, -1).flatten(0, 2)
    V = torch.baddbmm(torch.bmm(a * w, a.transpose(1, 2)), E, E.transpose(1, 2), alpha=-1)
    return U.reshape(B, H, R, T, -1).permute(0, 3, 1, 2, 4), V.reshape(B, T, H, R, R), pm


def quad_stats(A, x, sc):
    """Efficient scores of all squares and products a(x_j) a(x_l), j <= l, at once, common to all thresholds.
    A (B, n, P, H): one function per group; sc (B, H, 2): the scales of squares and of products.
    Returns U (B, H, T, outcomes), V (B, H, T, T) with T = P (P + 1) / 2; absent covariates give zeros."""
    B, n, P, H = A.shape
    j, l = torch.triu_indices(P, P, 0, device=A.device)
    pick = lambda i: torch.nn.functional.one_hot(i, P).to(A.dtype).t()
    A = A.transpose(2, 3)                                                                     # (B, n, H, P)
    q = (A @ pick(j)) * (A @ pick(l)) * torch.where(j == l, sc[..., :1], sc[..., 1:])[:, None]
    a, U, E = common_parts(q.flatten(2), x)
    per = lambda t: t.reshape(B, -1, H, len(j)).transpose(1, 2).flatten(0, 1)                 # (B H, rows, T)
    a, E = per(a), per(E)
    w = x["w"][:, None, :, None].expand(-1, H, -1, -1).flatten(0, 1)
    V = torch.baddbmm(torch.bmm((a * w).transpose(1, 2), a), E.transpose(1, 2), E, alpha=-1)
    return U.reshape(B, H, len(j), -1), V.reshape(B, H, len(j), len(j))


def spread_stats(A, x, sc):
    """Efficient scores of the directions a(x_j) a(x_l) (1 - 2 F(eta_k)), j <= l, all at once. They are what a random
    part of the linear predictor with variance v(x) = sum c_jl a(x_j) a(x_l) adds to first order, as with slopes that vary
    between subjects or a mixture of two groups: E F(eta + d) = F(eta) + v F''(eta) / 2, and F'' / F' = 1 - 2 F.
    Arguments and values as in quad_stats."""
    B, n, P, H = A.shape
    j, l = torch.triu_indices(P, P, 0, device=A.device); T = len(j)
    pick = lambda i: torch.nn.functional.one_hot(i, P).to(A.dtype).t()
    A = A.transpose(2, 3)                                                                     # (B, n, H, P)
    q = (A @ pick(j)) * (A @ pick(l)) * torch.where(j == l, sc[..., :1], sc[..., 1:])[:, None]
    Q = (x["tk"][..., None] * q.flatten(2)[:, None]).flatten(1, 2)                            # (B, J n, H T)
    D = x["left"].flatten(1, 2); r, D = x.get("rs", D[..., :1]), D[..., 1:]
    R = torch.baddbmm(Q, D, torch.bmm(x["Li"].transpose(1, 2), torch.bmm(x["Li"], torch.bmm(D.transpose(1, 2), Q))), alpha=-1)
    U = torch.bmm(R.transpose(1, 2), r)
    R = R.reshape(B, -1, H, T).transpose(1, 2).flatten(0, 1)
    return U.reshape(B, H, T, -1), torch.bmm(R.transpose(1, 2), R).reshape(B, H, T, T)


def log_bf(U, V, mu=None, both=False):
    """U'(I + V)^-1 U / 2 - log det(I + V) / 2 for every column of U (..., M, outcomes), V (..., M, M): the factor of
    coefficients c ~ N(0, I). With mu (the mean of c) it is (U + mu)'(I + V)^-1 (U + mu) / 2 - mu'mu / 2
    - log det(I + V) / 2, which favours one sign of a direction; with both, c has mean mu or -mu with equal chances, and
    the factor stays the same when U changes its sign."""
    I = torch.eye(V.shape[-1], dtype=V.dtype, device=V.device)
    V = 0.5 * (V + V.transpose(-1, -2))
    L, info = torch.linalg.cholesky_ex(V + I)
    if (info > 0).any():                                       # not expected: V is a Gram matrix up to rounding
        d = torch.diagonal(V, dim1=-2, dim2=-1).clamp(min=0).sum(-1)[..., None, None]
        L = torch.where((info > 0)[..., None, None], torch.linalg.cholesky_ex(V + (1.0 + 1e-3 * d) * I)[0], L)
    if mu is not None and both:
        v = torch.linalg.solve_triangular(L, torch.cat([U, mu[..., None].expand(*U.shape[:-1], 1)], -1), upper=False)
        v, m = v[..., :-1], v[..., -1:]
        t = (v * m).sum(-2).abs()
        return 0.5 * (v.square().sum(-2) + m.square().sum(-2)) + t + torch.nn.functional.softplus(-2.0 * t) - math.log(2.0) \
            - torch.log(torch.diagonal(L, dim1=-2, dim2=-1)).sum(-1)[..., None] - 0.5 * mu.square().sum(-1)[..., None]
    if mu is not None:
        U = U + mu[..., None]
    v = torch.linalg.solve_triangular(L, U, upper=False)
    out = 0.5 * v.square().sum(-2) - torch.log(torch.diagonal(L, dim1=-2, dim2=-1)).sum(-1)[..., None]
    return out if mu is None else out - 0.5 * mu.square().sum(-1)[..., None]


# ---------------------------------------------------------------- parts
class OwnLayer(nn.Module):
    """The first of the four maps of an exchangeable layer: every token on its own."""

    def __init__(self, d_in, d_out):
        super().__init__()
        self.a = nn.Linear(d_in, d_out)

    def forward(self, h, m):
        return self.a(h) * m


class Directions(nn.Module):
    """The outcome-free exchangeable network: one hidden vector per (row, covariate). For comparison: layers = 0 gives the
    twelve covariate inputs themselves, so every direction is a linear combination of fixed functions; ctx = 0 leaves out
    all means over rows and covariates, so a direction is a fixed function of the row's own values."""

    def __init__(self, hidden, layers, ctx=1):
        super().__init__()
        self.depth, self.ctx = layers, ctx
        if layers == 0:
            return
        layer = ExLayer if ctx else OwnLayer
        self.tok_in = layer(D_DTOK, hidden)
        self.row_in = nn.Linear(D_DROW, hidden, bias=False)
        self.rowmean_in = nn.Linear(D_DROW, hidden, bias=False) if ctx else None
        self.layers = nn.ModuleList([layer(hidden, hidden) for _ in range(layers - 1)])

    def forward(self, dtok, drow, m):
        if self.depth == 0:
            return dtok * m
        r = self.row_in(drow)[:, :, None, :]
        if self.ctx:
            r = r + self.rowmean_in(drow.mean(1))[:, None, None, :]
        h = torch.relu(self.tok_in(dtok, m) + r * m)
        for L in self.layers:
            h = torch.relu(h + L(h, m))
        return h


def lme(e, m, w=None):
    """log of the mean of exp(e) over the real members (m = 1) of e (B, S, d); 0 for an empty set. With w (B, S, d) the
    mean is weighted by exp(w), scaled to sum to 1 over the real members."""
    cnt = m.sum(1, keepdim=True); off = m[..., None] == 0
    if w is None:
        v = torch.logsumexp(e.masked_fill(off, -1e4), 1) - torch.log(cnt.clamp(min=1.0))
    else:
        v = torch.logsumexp((e + w).masked_fill(off, -1e4), 1) - torch.logsumexp(w.masked_fill(off, -1e4), 1)
    return v.masked_fill(cnt == 0, 0.0)


def set_pool(e, m):
    """Mean, maximum and log-mean-exp over the real members (m = 1) of a set of vectors e (B, S, d)."""
    cnt = m.sum(1, keepdim=True)
    mean = (e * m[..., None]).sum(1) / cnt.clamp(min=1.0)
    mx = e.masked_fill(m[..., None] == 0, -1e4).amax(1).masked_fill(cnt == 0, 0.0)
    return torch.cat([mean, mx, lme(e, m)], -1)


class EqBody(EqNet):
    """The direct network without its head: the pooled features (B, 4 hidden)."""

    def __init__(self, hidden, layers):
        super().__init__(hidden=hidden, layers=layers)
        del self.rho

    def forward(self, tok, rowf, cmask):
        n = tok.shape[1]; m = cmask[:, None, :, None]
        r = self.row_in(rowf)[:, :, None, :] + self.rowmean_in(rowf.mean(1))[:, None, None, :]
        h = torch.relu(self.tok_in(tok, m) + r * m)
        for L in self.layers:
            h = torch.relu(h + L(h, m))
        c = torch.cat([h.mean(1), self.lin(h).sum(1) / math.sqrt(n)], -1)
        cm = cmask[:, :, None]
        return torch.cat([c.masked_fill(cm == 0, float("-inf")).amax(1), (c * cm).sum(1) / cm.sum(1).clamp(min=1.0)], -1)


def mlp(*d):
    L = []
    for i in range(len(d) - 1):
        L.append(nn.Linear(d[i], d[i + 1]))
        if i < len(d) - 2:
            L.append(nn.ReLU())
    return nn.Sequential(*L)


class BFNet(nn.Module):
    """hidden, layers   the direction network (layers = 0: none, the directions are linear in the twelve covariate inputs)
    ctx              0 = the direction network without means over rows and covariates
    h1, r1           groups and directions per group for one covariate (each direction has a value per threshold)
    h0, r0           the same for the whole row
    h2, r2           groups and factors per group for pairs of covariates (0 groups = no pairs)
    h3, r3           the same for products of three covariates (0 = none)
    hq               groups of the factor of all squares and products of two covariates at once (0 = none)
    hv               groups of the same factor for a variance of the linear predictor (spread_stats; 0 = none)
    joint            also the factor of all covariates at once, per group
    psi              1 = a direction may also depend on the linear predictor eta_k of its threshold, through the same
                     learned coefficients of eta_k, eta_k^2 and eta_k^3 for every k (scale, link and mixture misfits)
    mean             1 = the coefficients of the directions have a learned mean (not those of the joint factor);
                     2 = this mean or its negative, with equal chances, so no sign of a misfit is preferred
    pw               1 = the weights of the places (covariates, pairs, groups) are learned functions of the covariates
                     and the fitted values, like the directions; 0 = equal weights of covariates and of pairs
    nodes            M > 0 = the prior of the coefficients of the single covariates and of the whole row is not normal but
                     sits on 2 M learned points (c and -c), and their factors are exact likelihood ratios (node_lr)
    nodes2           the same for the pairs of covariates
    sym              0 = M learned points instead, with no mirrored ones, so a sign of a misfit can be preferred
    pure             1 = the score is the averaged factor itself, a log Bayes factor under a learned mixture of
                     priors for the misfit; 0 = a small network adds a correction
    cut              1 = this correction is multiplied by 10 / sqrt(n), so it vanishes as n grows
    vn               1 = the scale of a direction also follows its own information v and the mean weight w of the set,
                     v^(-a/2) w^(b/2) with learned a and b per direction (a = b = 1: every direction has the same spread
                     over the rows, whatever covariate it comes from), and the weight of a place follows v
    emb, head        widths of the networks of that correction
    eq               width of a part that reads the responses (0 = none)"""

    def __init__(self, d_set=6, hidden=32, layers=3, h1=4, r1=4, h0=2, r0=4, h2=2, r2=4, h3=0, r3=4, hq=0, hv=0, joint=1, psi=0, mean=0, pw=0, nodes=0, nodes2=0, sym=1, pure=0, cut=0, vn=0, emb=32,
                 head=64, eq=0, ctx=1):
        super().__init__()
        hidden = hidden if layers else D_DTOK
        self.h1, self.r1, self.h0, self.r0, self.h2, self.r2, self.joint = h1, r1, h0, r0, h2, r2, joint
        self.h3, self.r3 = h3, r3
        self.dir = Directions(hidden, layers, ctx)
        self.g1 = nn.Linear(hidden, h1 * r1 * JMAX)
        self.g0 = nn.Linear(hidden, h0 * r0 * JMAX) if h0 else None
        self.psi, self.hq, self.hv = psi, hq, hv
        if hq:
            self.aq = nn.Linear(hidden, hq)
            self.sq = nn.Parameter(torch.zeros(hq, 2))
        if hv:
            self.av = nn.Linear(hidden, hv)
            self.sv = nn.Parameter(torch.zeros(hv, 2))
        if psi:
            self.c1 = nn.Linear(hidden, h1 * r1 * 3)
            self.c0 = nn.Linear(hidden, h0 * r0 * 3) if h0 else None
        self.scale = nn.Linear(d_set, h1 * r1 + h0 * r0 + h2 * r2)
        nn.init.zeros_(self.scale.weight); nn.init.zeros_(self.scale.bias)
        self.mean, self.pw = mean, pw
        self.mu = nn.ParameterList([nn.Parameter(torch.zeros(h, r) if mean == 1 else 0.3 * torch.randn(h, r))
                                    for h, r in ((h1, r1), (h0, r0), (h2, r2))]) if mean else None
        self.pure, self.cut, self.nodes, self.sym = pure, cut, nodes, bool(sym)
        assert not ((nodes or nodes2) and mean), "the points have no mean"
        if nodes:
            self.C1, self.C0 = nn.Parameter(torch.randn(h1, nodes, r1)), nn.Parameter(torch.randn(h0, nodes, r0)) if h0 else None
            self.q1, self.q0 = nn.Parameter(torch.zeros(h1, nodes)), nn.Parameter(torch.zeros(h0, nodes)) if h0 else None
        self.nodes2 = nodes2 if h2 else 0
        if self.nodes2:
            self.C2, self.q2 = nn.Parameter(torch.randn(h2, nodes2, r2)), nn.Parameter(torch.zeros(h2, nodes2))
        self.vn = vn
        if vn:                                           # for single covariates, the whole row, pairs, hq and hv
            size = (h1 * r1, h0 * r0, h2 * r2, hq, hv); half = lambda: nn.ParameterList([nn.Parameter(torch.full((k,), 0.5)) for k in size])
            self.va, self.vb = half(), half()
            self.ve = nn.ParameterList([nn.Parameter(torch.zeros(k)) for k in (h1, h2)])
            self.scale_q = nn.Linear(d_set, hq + hv) if hq + hv else None
            if hq + hv:
                nn.init.zeros_(self.scale_q.weight); nn.init.zeros_(self.scale_q.bias)
        assert not (pure and eq), "eq needs the correction network"
        d, nz = 3 * emb, h1 + h0 + (h1 if joint else 0) + h2 + h3 + hq + hv
        if not pure:
            self.phi1 = mlp(h1 + 2 * h1 * r1 + d_set, emb, emb)
        if h2:
            self.a2 = nn.Linear(hidden, h2 * r2)
            if not pure:
                self.phi2 = mlp(h2 + 2 * h2 * r2 + d_set, emb, emb); d += 3 * emb
        if h3:
            self.a3, self.scale3 = nn.Linear(hidden, h3 * r3), nn.Linear(d_set, h3 * r3)
            nn.init.zeros_(self.scale3.weight); nn.init.zeros_(self.scale3.bias)
        self.prior = nn.Linear(d_set, nz)
        nn.init.zeros_(self.prior.weight); nn.init.constant_(self.prior.bias, -math.log(nz))
        if pw:
            self.w1, self.wg = nn.Linear(hidden, h1), nn.Linear(hidden, nz, bias=False)
            nn.init.zeros_(self.w1.weight); nn.init.zeros_(self.w1.bias); nn.init.zeros_(self.wg.weight)
            self.w2 = nn.Linear(hidden, 4 * h2) if h2 else None              # a pair: the product of two such vectors, summed
            self.w3 = nn.Linear(hidden, 4 * h3) if h3 else None
        self.eq = EqBody(eq, 3) if eq else None
        if not pure:
            self.rho = mlp(d + nz + 4 * eq + d_set, head, head, 1)
            with torch.no_grad():
                self.rho[-1].weight.mul_(0.1)

    def own_scale(self, k, v, x):
        """The factor v^(-a/2) w^(b/2) of the directions of part k; v (..., directions) >= 0, of order 1, sets first."""
        w = torch.log(x["w"].mean(1).clamp(min=1e-4)).reshape(-1, *[1] * (v.dim() - 1))
        return torch.exp(0.5 * (self.vb[k].float() * w - self.va[k].float() * torch.log(v.clamp(min=0.0) + 1e-3)))

    def stats(self, x):
        """Log Bayes factors and standardised statistics, outside autocast; the last axis runs over the outcome vectors."""
        cm = x["cmask"]; m = cm[:, None, :, None]; dev = cm.device
        B, n, P, _ = x["dtok"].shape
        h = self.dir(x["dtok"], x["drow"], m)
        J = x["l0"].shape[-1]
        H, R, H0, R0 = self.h1, self.r1, self.h0, self.r0
        M1, M0 = H * R, H0 * R0; S = P * M1
        e, fl = x["ek"], torch.nn.functional.linear
        E = torch.stack([e, e * e - 1.0, e ** 3 / 3.0 - e], -1) if self.psi else None         # (B, n, J, 3)
        l0, l1 = x["l0"], x["l1"]
        W1, b1 = self.g1.weight.view(M1, JMAX, -1), self.g1.bias.view(M1, JMAX)
        g = [fl(h, W1[:, k], b1[:, k]) for k in range(J)]                                     # each (B, n, P, M1)
        extra = []                                                # (layer output, its factor for every threshold)
        if self.psi:
            Wc, bc = self.c1.weight.view(M1, 3, -1), self.c1.bias.view(M1, 3)
            extra = [(fl(h, Wc[:, t], bc[:, t]), E[..., t]) for t in range(3)]
        h0 = (h * m).sum(2) / m.sum(2).clamp(min=1.0) if self.h0 else None
        g0 = self.g0(h0) if self.h0 else None
        c0 = self.c0(h0) if self.h0 and self.psi else None
        a2 = self.a2(h) if self.h2 and P > 1 else None
        a3 = self.a3(h) if self.h3 and P > 2 else None
        aq = self.aq(h) if self.hq else None
        av = self.av(h) if self.hv else None
        sc = torch.exp(self.scale(x["sets"]))
        mu1, mu0, mu2 = (u.float() for u in self.mu) if self.mu is not None else (None, None, None)
        both = self.mean == 2
        out = {}
        if self.pw:
            hm = h.mean(1)                                                                    # (B, P, hidden)
            out["w1"] = self.w1(hm).float()
            out["wg"] = self.wg((hm * cm[..., None]).sum(1) / cm.sum(1, keepdim=True).clamp(min=1.0)).float()
            if a2 is not None:
                j, l = torch.triu_indices(P, P, 1, device=dev)
                c = self.w2(hm).reshape(B, P, self.h2, 4)
                out["w2"] = (c[:, j] * c[:, l]).sum(-1).float()
            if a3 is not None:
                j, l, k = torch.combinations(torch.arange(P, device=dev), 3).t()
                c = self.w3(hm).reshape(B, P, self.h3, 4)
                out["w3"] = (c[:, j] * c[:, l] * c[:, k]).sum(-1).float()
        with torch.autocast(device_type=dev.type, enabled=False):
            sc = sc.float() * 3.0 / math.sqrt(n)                       # V is of order 1 at the start, whatever n is
            at = lambda t, k: t[:, :, k, None, None]
            Q = []
            for k in range(J):                                    # L_i'g_i, threshold by threshold
                q = g[k].float() * at(l0, k)
                if k + 1 < J:
                    q = torch.addcmul(q, at(l1, k).expand_as(q), g[k + 1].float())
                for c, f in extra:
                    t = l0[..., k] * f[..., k] + (l1[..., k] * f[..., k + 1] if k + 1 < J else 0.0)
                    q = torch.addcmul(q, t[:, :, None, None].expand_as(q), c.float())
                Q.append(q.reshape(B, n, S))
            U, V, res = project(torch.cat(Q, 1), x)
            d = (sc[:, None, :M1] * cm[:, :, None]).reshape(B, S)                             # scales; absent covariates out
            if self.vn:
                v = torch.diagonal(V, dim1=1, dim2=2).reshape(B, P, M1) * 9.0 / n
                d = d * self.own_scale(0, v, x).reshape(B, S)
                out["e1"] = self.ve[0].float() * torch.log(v.clamp(min=0.0).reshape(B, P, H, R).mean(-1) + 1e-3)
            V = V * d[:, :, None] * d[:, None, :]
            U1 = (U * d[..., None]).reshape(B, P, H, R, -1)
            V1 = V.reshape(B, P, H, R, P, H, R)
            i, k = torch.arange(P, device=dev)[:, None], torch.arange(H, device=dev)
            Vb = V1[:, i, k[None, :], :, i, k[None, :], :].permute(2, 0, 1, 3, 4)             # (B, P, H, R, R)
            if self.nodes:
                out["l1"] = node_lr(U1, (res * d[:, None]).reshape(B, J * n, P, H, R), self.C1.float(), self.q1.float(), x, self.sym)
            else:
                out["l1"] = log_bf(U1, Vb, mu1, both)                                         # (B, P, H, outcomes)
            v1 = torch.diagonal(Vb, dim1=-2, dim2=-1).clamp(min=0.0) + 1e-2
            out["t1"] = (U1 / torch.sqrt(v1)[..., None]).flatten(2, 3)
            out["v1"] = torch.log(v.clamp(min=0.0) + 1e-2) if self.vn else torch.log(v1).flatten(2)
            if self.joint:
                Vj = V1.permute(0, 2, 5, 1, 3, 4, 6)[:, k, k].reshape(B, H, P * R, P * R)
                out["lj"] = log_bf(U1.transpose(1, 2).flatten(2, 3), Vj)                      # (B, H, outcomes)
            if H0:
                r = g0.float().reshape(B, n, M0, JMAX)[..., :J].transpose(2, 3)
                if self.psi:
                    r = r + torch.matmul(E, c0.float().reshape(B, n, M0, 3).transpose(2, 3))
                k0 = torch.arange(H0, device=dev)
                U0, V0, res = joint_stats(r * sc[:, None, None, M1:M1 + M0], x)
                if self.vn:
                    f = sc[:, M1:M1 + M0] * math.sqrt(n) / 3.0
                    d0 = self.own_scale(1, torch.diagonal(V0, dim1=1, dim2=2) / f.square(), x)
                    U0, V0, res = U0 * d0[..., None], V0 * d0[:, :, None] * d0[:, None, :], res * d0[:, None]
                V0 = V0.reshape(B, H0, R0, H0, R0).permute(0, 1, 3, 2, 4)[:, k0, k0]
                U0 = U0.reshape(B, H0, R0, -1)                                                # l0: (B, H0, outcomes)
                out["l0"] = log_bf(U0, V0, mu0, both) if not self.nodes else \
                    node_lr(U0[:, None], res.reshape(B, J * n, 1, H0, R0), self.C0.float(), self.q0.float(), x, self.sym)[:, 0]
            if a2 is not None:
                A = a2.float() * m * (math.sqrt(3.0 / math.sqrt(n)) if self.vn else torch.sqrt(sc[:, None, None, M1 + M0:]))
                f = sc[:, M1 + M0:] * math.sqrt(n) / 3.0                                          # the scale of the set alone
                if self.nodes2:
                    u2, U2, E2, pm = pair_stats(A, x, self.r2, parts=True)
                    if self.vn:                                                                # (B, pairs, H2 R2) and back
                        fold = lambda t: t.reshape(B, self.h2 * self.r2, -1).transpose(1, 2)
                        v = fold((u2.square() * x["w"][..., None]).sum(1) - E2.square().sum(1))
                        out["e2"] = self.ve[1].float() * torch.log(v.clamp(min=0.0).reshape(B, -1, self.h2, self.r2).mean(-1) + 1e-3)
                        d2 = (f[:, None] * self.own_scale(2, v, x)).transpose(1, 2).flatten(1)
                        u2, U2, E2 = u2 * d2[:, None], U2 * d2[..., None], E2 * d2[:, None]
                    out["l2"] = node_pairs(u2, U2, E2, self.C2.float(), self.q2.float(), x, self.sym)
                if not (self.nodes2 and self.pure):
                    U2, V2, pm = pair_stats(A, x, self.r2)
                    if self.vn:
                        v = torch.diagonal(V2, dim1=-2, dim2=-1)                               # (B, pairs, H2, R2)
                        d2 = f[:, None] * self.own_scale(2, v.flatten(2), x); d2 = d2.reshape(v.shape)
                        out["e2"] = self.ve[1].float() * torch.log(v.clamp(min=0.0).mean(-1) + 1e-3); raw = v
                        U2, V2 = U2 * d2[..., None], V2 * d2[..., None] * d2[..., None, :]
                    if not self.nodes2:
                        out["l2"] = log_bf(U2, V2, mu2, both)                                      # (B, pairs, H2, outcomes)
                    v2 = torch.diagonal(V2, dim1=-2, dim2=-1).clamp(min=0.0) + 1e-2
                    out["t2"] = (U2 / torch.sqrt(v2)[..., None]).flatten(2, 3)
                    out["v2"] = torch.log(raw.clamp(min=0.0) + 1e-2 if self.vn else v2).flatten(2)
                out["pm"] = pm
            if a3 is not None:
                f = torch.exp(self.scale3(x["sets"]).float() / 3.0) * (3.0 / math.sqrt(n)) ** (1.0 / 3.0)
                U3, V3, out["tm"] = pair_stats(a3.float() * m * f[:, None, None], x, self.r3, of=3)
                out["l3"] = log_bf(U3, V3)                                                         # (B, triples, H3, outcomes)
            sh = torch.exp(self.scale_q(x["sets"]).float()) if self.vn and self.hq + self.hv else None
            def whole(U, V, k, f):                                   # one scale for all products of a group
                if self.vn:
                    v = torch.diagonal(V, dim1=-2, dim2=-1).sum(-1) / x["cmask"].sum(1, keepdim=True)
                    f = f * self.own_scale(k, v, x)
                    U, V = U * f[..., None, None], V * f[..., None, None].square()
                return log_bf(U, V)
            if aq is not None:
                r = torch.exp(self.sq.float())[None].expand(B, -1, -1) * 3.0 / math.sqrt(n)
                out["lq"] = whole(*quad_stats(aq.float() * m, x, r), 3, None if sh is None else sh[:, :self.hq])       # (B, HQ, outcomes)
            if av is not None:
                r = torch.exp(self.sv.float())[None].expand(B, -1, -1) * 3.0 / math.sqrt(n)
                out["lv"] = whole(*spread_stats(av.float() * m, x, r), 4, None if sh is None else sh[:, self.hq:])     # (B, HV, outcomes)
        return out

    def places(self, st, x):
        """(B, places, outcomes): the factor of every group and place, those of single covariates and of pairs averaged."""
        cm = x["cmask"]
        def pool(l, m, w):                                                                    # l (B, members, groups, outcomes)
            w = None if w is None else w[..., None].expand_as(l).flatten(2)
            return lme(l.flatten(2), m, w).reshape(len(l), l.shape[2], -1)
        add = lambda a, b: st[a] + st[b] if a in st and b in st else st.get(a, st.get(b))
        z = [pool(st["l1"], cm, add("w1", "e1"))]
        if self.joint:
            z.append(st["lj"])
        if self.h0:
            z.append(st["l0"])
        if self.h2:
            z.append(pool(st["l2"], st["pm"], add("w2", "e2")) if "l2" in st else z[0].new_zeros(len(cm), self.h2, z[0].shape[-1]))
        if self.h3:
            z.append(pool(st["l3"], st["tm"], st.get("w3")) if "l3" in st else z[0].new_zeros(len(cm), self.h3, z[0].shape[-1]))
        if self.hq:
            z.append(st["lq"])
        if self.hv:
            z.append(st["lv"])
        return torch.cat(z, 1)

    def forward(self, x):
        """The score of every data set (B), or (B, 1 + R) with R draws from the fitted model."""
        st = self.stats(x)
        sets, cm = x["sets"], x["cmask"]
        z = self.places(st, x)
        w = self.prior(sets).float() + (st["wg"] if self.pw else 0.0)
        bf = torch.logsumexp(z + w[..., None], 1)                                             # the averaged factor
        C = bf.shape[1]
        if not self.pure:
            up = lambda t: t if C == 1 else t.repeat_interleave(C, 0)                         # one row per outcome vector
            each = lambda t: t.movedim(-1, 1).flatten(0, 1)
            sc = up(sets)
            add = lambda l, t, v: torch.cat([torch.asinh(each(l)), each(t), up(v), sc[:, None, :].expand(-1, v.shape[1], -1)], -1)
            parts = [set_pool(self.phi1(add(st["l1"], st["t1"], st["v1"])).float(), up(cm))]
            if self.h2:
                parts.append(set_pool(self.phi2(add(st["l2"], st["t2"], st["v2"])).float(), up(st["pm"])) if "l2" in st
                             else torch.zeros(len(sc), 3 * self.phi2[-1].out_features, device=sets.device))       # no pair
            if self.eq is not None:
                assert C == 1, "the part that reads the outcome needs refits"
                parts.append(self.eq(x["tok"], x["rowf"], cm).float())
            more = self.rho(torch.cat(parts + [torch.asinh(each(z)), sc], -1)).float().reshape(-1, C)
            bf = bf + (more * 10.0 / math.sqrt(x["drow"].shape[1]) if self.cut else more)
        return bf[:, 0] if "rs" not in x else bf


# ---------------------------------------------------------------- building and calling
BF_KEYS = ("hidden", "layers", "h1", "r1", "h0", "r0", "h2", "r2", "h3", "r3", "hq", "hv", "joint", "psi", "mean", "pw", "nodes", "nodes2", "sym", "pure", "cut", "vn", "emb", "head",
           "eq", "ctx")


def build_m(cfg):
    d_set = 2 + len(cfg["kset"])
    if cfg["arch"] == "bfnet":
        return BFNet(d_set=d_set, **{k: cfg[k] for k in BF_KEYS if k in cfg})
    if cfg["arch"] == "eqnet":
        return EqNet(d_set=d_set, hidden=cfg.get("hidden", 32), layers=cfg.get("layers", 3), head=cfg.get("head", 64))
    raise ValueError(cfg["arch"])


def needs_eq(cfg):
    return cfg["arch"] == "eqnet" or cfg.get("eq", 0) > 0


def forward_m(model, cfg, x):
    if cfg["arch"] == "eqnet":
        return model(x["tok"], x["rowf"], x["cmask"], x["sets"])
    return model(x)
