"""train.py -- training of the networks (network.py) on cached pools (make_cache.py).

Usage: python train.py --data <GOF_DATA> --train p2/T,p3/T[:SHARE] --wpool p2/W,p3/W --out DIR --epochs E
         --net arch=bfnet,hidden=32,h1=4,... [--rows 25600] [--lr LR] [--warmup 2] [--seed S] [--pair 0]
         [--copies 1] [--draws 0] [--steps 0] [--nce 1] [--bce 1] [--mirror 1] [--wflip 1] [--split 1] [--init DIR] [--power TAU] [--threads 2] [--gpu-data] [--limit N]

One step takes a batch of data sets with the same n: every set enters as itself (label 1 if misfit, 0 if null) and as
--copies of its bootstrap copies (label 0), which cycle through the stored copies by epoch. A pool with SHARE < 1
contributes that share of its sets to every epoch, a new random part each time. Loss: binary cross-entropy over all
members of the batch, plus --pair times the mean of softplus(score of a copy - score of its set) over the misfit sets
(what the bootstrap p-value looks at is the rank of a set among its own copies).
--draws R (networks of kind bfnet without eq): every misfit set is also compared with R outcome vectors drawn from its own
fitted model and scored at the same fit, which costs one pass of the network for all of them. The loss is then --bce
times the cross-entropy over the members of the batch plus --nce times the mean over the misfit sets of
-log(exp T_0 / sum_r exp T_r), T_0 the score of the set and T_1..T_R those of its draws (the log loss of picking the
observed outcome out of the R + 1; its optimum is the log density ratio given the covariates and the fit, up to a
constant of the data set). --copies 0 leaves the stored copies out; with --copies 0 --bce 0 the sets without misfit have no
part in the loss and are skipped. With --steps k every draw takes k steps of Fisher scoring towards its own fit, here and
in the p-values of the W pools.
--init DIR starts from the weights of a finished network (DIR/last.pt) with a fresh optimizer. --power TAU (with --draws R)
replaces the loss of the draws by -sigmoid((T_0 - c) / TAU), c the mean of the three order statistics of T_1..T_R around the
critical value of a 5% test: a smooth version of the share of rejections, for a short last stage.
--split 1 (with --copies 0 --bce 0) sends the sets of a batch through the network in one group per number of categories, so that
no array is padded to the cut points of a larger K; the gradient is that of the whole batch. The W pools are scored that way too.
--mirror 1 gives every covariate a random sign and reverses the categories in half of the sets, because the generators give
all misfits a positive coefficient; --wflip 1 does the same to the W pools, once and for all networks alike.
AdamW (weight decay 1e-4), linear warmup over --warmup epochs, then cosine decay to 0 at the last step, gradient norm
clipped at 1, bf16 autocast on a GPU that has it. --lr is the rate at the mean batch; by default 1e-3 sqrt(m / 32) with
m the mean number of members of a batch.
Every epoch is logged (loss and AUC on every W pool) in train_log.json and saved in checkpoint.pt; a rerun with the same
--out resumes there. The final weights are those of the last epoch (last.pt); a finished run leaves DONE.
"""
import argparse, json, math, os, time
import numpy as np
import torch
from torch import nn

from make_cache import Cache
from data_files import TYPES, set_low_priority
from network import build_m, feats_m, forward_m, mirror, needs_eq, turn

KSET = [2, 3, 4, 5]


def parse_net(s):
    out = {}
    for kv in s.split(","):
        k, v = kv.split("=")
        out[k] = v if k == "arch" else int(v)
    return out


def load_groups(folder, dev, limit=None, leave=()):
    """One dict of tensors per n: views of the memory maps, or copies on the GPU. leave: types of misfit that do not take part."""
    c = Cache(folder)
    tot = len(c); out = {}
    for n, g in c.groups.items():
        k = len(g["K"]) if not limit else max(1, min(len(g["K"]), round(limit * len(g["K"]) / tot)))
        G = {a: (torch.from_numpy(v[:k]) if dev.type == "cpu" else torch.from_numpy(np.ascontiguousarray(v[:k])).to(dev))
             for a, v in g.items()}
        G["p_np"] = np.asarray(g["p"][:k]).astype(np.int64)
        G["mis_np"] = (np.asarray(g["label"][:k]) > 0) & ~np.isin(np.asarray(g["type"][:k]), [TYPES.index(t) for t in leave])
        if "okc" in g:
            G["okc_np"] = np.asarray(g["okc"][:k]).astype(bool)
        out[n] = G
    return out


def take(G, idx, cidx, dev):
    """Arrays of the sets idx of one group and, for every column of cidx (m, c), one bootstrap copy of each set."""
    P = int(G["p_np"][idx].max())
    it = torch.from_numpy(idx).to(G["K"].device)
    X, K, p = G["X"][:, :, :P][it], G["K"][it].long(), G["p"][it].long()
    bf, lab = G["binf"][:, :P][it], G["label"][it].float()
    y, th, be = [G["y"][it].long()], [G["theta"][it]], [G["beta"][:, :P][it]]
    c = 0 if cidx is None else cidx.shape[1]
    for j in range(c):
        ct = torch.from_numpy(cidx[:, j]).to(it.device)
        y.append(G["yc"][it, ct].long()); th.append(G["thetac"][it, ct]); be.append(G["betac"][it, ct][:, :P])
    rep = lambda t: t.repeat((1 + c,) + (1,) * (t.dim() - 1))
    out = dict(X=rep(X.to(dev, non_blocking=True)), y=torch.cat(y), theta=torch.cat(th), beta=torch.cat(be), K=rep(K), p=rep(p),
               binf=rep(bf))
    out = {k: v.to(dev, non_blocking=True) for k, v in out.items()}
    return out, lab.to(dev)


def copy_index(ok, epoch, c):
    """(N, c): the bootstrap copies of this epoch for every set, the next good ones after a rotating start."""
    N, M = ok.shape
    order = ((epoch - 1) * c + np.arange(M)) % M
    rank = np.argsort(~ok[:, order], axis=1, kind="stable")                  # good copies first, in rotating order
    good = ok.sum(1)
    pick = rank[np.arange(N)[:, None], np.arange(c)[None, :] % np.maximum(good, 1)[:, None]]
    return order[pick], good > 0


def epoch_batches(pools, rows, rng, epoch, c, only=False):
    """(pool, n, idx, cidx) batches of equal n, ordered by p inside a pool and n so that padding can be trimmed; with only,
    the sets with a misfit alone."""
    out = []
    for k, (groups, share) in enumerate(pools):
        for n, G in groups.items():
            N = len(G["p_np"])
            ci, has = copy_index(G["okc_np"], epoch, c) if c else (None, np.ones(N, bool))
            idx = np.nonzero(has & G["mis_np"] if only else has)[0]
            if share < 1:
                idx = idx[rng.random(len(idx)) < share]
            idx = idx[rng.permutation(len(idx))]
            idx = idx[np.argsort(G["p_np"][idx], kind="stable")]
            bs = max(1, rows // (n * (1 + c)))
            out += [(k, n, idx[i:i + bs], None if ci is None else ci[idx[i:i + bs]]) for i in range(0, len(idx), bs)]
    return [out[i] for i in rng.permutation(len(out))]


def auc(s, y):
    r = np.argsort(np.argsort(s)) + 1.0
    n1 = y.sum(); n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else float("nan")


def inputs_of(d, cfg, gen=None, u=None, draws=None, steps=0):
    eq = needs_eq(cfg)
    if eq and cfg.get("randres"):                        # the randomised quantile residual of the direct network
        if u is None:
            u = torch.rand(d["y"].shape, generator=gen, device=d["y"].device, dtype=torch.float64)
    else:
        u = None
    return feats_m(**d, kset=cfg["kset"], eq=eq, u=u, v3=bool(cfg.get("randres")), draws=draws, steps=steps, lev=cfg.get("lev", 0))


def can_draw(cfg):
    return cfg["arch"] == "bfnet" and not needs_eq(cfg)


def turned(d, G, idx, n):
    """Evaluation sets with random signs: every covariate of every set, and the order of the categories in half of the sets
    (the same for every network). The generators give all misfits a positive coefficient."""
    if "flip_np" not in G:
        g = np.random.default_rng(8_000_000 + n); N = len(G["p_np"])
        G["flip_np"] = np.where(g.random((N, 32)) < 0.5, -1.0, 1.0).astype(np.float32), g.random(N) < 0.5
    f = lambda a: torch.from_numpy(a[idx]).to(d["X"].device)
    X, y, th, be = turn(d["X"], d["y"], d["theta"], d["beta"], d["K"], f(G["flip_np"][0][:, :d["X"].shape[2]]), f(G["flip_np"][1]))
    return {**d, "X": X, "y": y, "theta": th, "beta": be}


def draw_loss(o, draws, power):
    """o (m, 1 + draws): scores of the observed outcome and of its draws; one value for every set."""
    if power:
        k = max(2, round(0.05 * (draws + 1)))
        c = o[:, 1:].topk(k + 1, 1).values[:, k - 2:].mean(1)
        return -torch.sigmoid((o[:, 0] - c) / power)
    return torch.logsumexp(o, 1) - o[:, 0]


def by_K(d):
    """The parts of a batch with the same number of categories: (index, arrays)."""
    for K in torch.unique(d["K"]).tolist():
        i = torch.nonzero(d["K"] == K).squeeze(1)
        yield i, {key: v[i] for key, v in d.items()}


@torch.no_grad()
def rank_p(model, cfg, G, n, dev, rows, R=199, amp=False, steps=0, flip=False):
    """p-values of all sets of one group from R outcomes drawn at their fit; the same draws for every network."""
    order = np.argsort(G["p_np"], kind="stable"); bs = max(1, rows // n); out = np.empty(len(order))
    for k in range(0, len(order), bs):
        idx = order[k:k + bs]
        g = torch.Generator(device=dev); g.manual_seed(7_000_000 + 1000 * n + k // bs)
        d, _ = take(G, idx, None, dev)
        if flip:
            d = turned(d, G, idx, n)
        U = torch.rand((len(idx), n, R), generator=g, device=dev); T = torch.empty((len(idx), R + 1), device=dev)
        for i, q in by_K(d):
            with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp):
                T[i] = forward_m(model, cfg, inputs_of(q, cfg, draws=U[i], steps=steps)).float()
        out[idx] = ((1.0 + (T[:, 1:] >= T[:, :1] - 1e-12).sum(1)) / (R + 1.0)).cpu().numpy()
    return out


@torch.no_grad()
def evaluate(model, cfg, W, dev, amp, rows, steps=0, flip=False):
    model.eval(); lossf = nn.BCEWithLogitsLoss(reduction="sum"); tot = 0.0; S, Y = [], []
    for n, G in W.items():
        order = np.argsort(G["p_np"], kind="stable"); bs = max(1, rows // n)
        for k in range(0, len(order), bs):
            idx = order[k:k + bs]
            d, lab = take(G, idx, None, dev)
            if flip:
                d = turned(d, G, idx, n)
            u = G["u0"][torch.from_numpy(idx)].to(dev) if cfg.get("randres") else None
            with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp):
                out = forward_m(model, cfg, inputs_of(d, cfg, u=u))
            tot += lossf(out.float(), lab).item(); S.append(out.float().cpu().numpy()); Y.append(lab.cpu().numpy())
    S, Y = np.concatenate(S), np.concatenate(Y); rk = {}
    if can_draw(cfg):                                    # share of p <= .05 from 99 draws at the fit
        q = [(rank_p(model, cfg, G, n, dev, max(n, rows // 4), 99, amp, steps, flip), G["label"].cpu().numpy(), G["K"].cpu().numpy()) for n, G in W.items()]
        p, l, K = (np.concatenate(v) for v in zip(*q))
        rk = dict(level=float(np.mean(p[l == 0] <= .05)), binary=float(np.mean(p[(l == 1) & (K == 2)] <= .05)),
                  ordinal=float(np.mean(p[(l == 1) & (K > 2)] <= .05)))
    return tot / len(Y), auc(S, Y), rk


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.environ.get("GOF_DATA")); ap.add_argument("--train", required=True)
    ap.add_argument("--wpool", required=True); ap.add_argument("--out", required=True); ap.add_argument("--net", required=True)
    ap.add_argument("--epochs", type=int, required=True); ap.add_argument("--rows", type=int, default=25600)
    ap.add_argument("--lr", type=float, default=None); ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--warmup", type=float, default=2.0); ap.add_argument("--seed", type=int, default=20261601)
    ap.add_argument("--pair", type=float, default=0.0); ap.add_argument("--copies", type=int, default=1)
    ap.add_argument("--draws", type=int, default=0); ap.add_argument("--nce", type=float, default=1.0)
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--leave", default="", help="types of misfit to leave out of the training sets, comma separated")
    ap.add_argument("--bce", type=float, default=1.0)
    ap.add_argument("--mirror", type=int, default=1); ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--wflip", type=int, default=1); ap.add_argument("--split", type=int, default=1)
    ap.add_argument("--init", default=None); ap.add_argument("--power", type=float, default=0.0)
    ap.add_argument("--threads", type=int, default=2); ap.add_argument("--gpu-data", action="store_true")
    ap.add_argument("--limit", type=int, default=None); ap.add_argument("--low", action="store_true")
    ap.add_argument("--device", default="cuda"); ap.add_argument("--no-amp", action="store_true")
    a = ap.parse_args()
    if a.low:
        set_low_priority(a.threads)
    else:
        torch.set_num_threads(a.threads)
    dev = torch.device(a.device if (a.device != "cuda" or torch.cuda.is_available()) else "cpu")
    os.makedirs(a.out, exist_ok=True)
    cfg = dict(parse_net(a.net), kset=KSET, study="averaged")
    with open(os.path.join(a.out, "config.json"), "w") as f:
        json.dump(cfg, f, indent=1)
    t_start = time.time()
    root = os.path.join(a.data, "cache"); ddev = dev if a.gpu_data else torch.device("cpu")
    pools = []
    for s in a.train.split(","):
        name, _, share = s.partition(":")
        pools.append((load_groups(os.path.join(root, name), ddev, a.limit, a.leave.split(",") if a.leave else ()), float(share) if share else 1.0))
    W = {s: load_groups(os.path.join(root, s), ddev) for s in a.wpool.split(",")}
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    gen = torch.Generator(device=dev); gen.manual_seed(a.seed + 1)
    model = build_m(cfg).to(dev)
    if a.init:
        model.load_state_dict(torch.load(os.path.join(a.init, "last.pt"), map_location=dev))
    assert not a.draws or can_draw(cfg), "this network cannot score draws at the fit"
    amp = dev.type == "cuda" and not a.no_amp and torch.cuda.get_device_capability(dev)[0] >= 8
    only = a.copies == 0 and a.bce == 0
    first = epoch_batches(pools, a.rows, np.random.default_rng(0), 1, a.copies, only)
    steps_ep = len(first); members = sum(len(b[2]) for b in first) * (1 + a.copies)
    lr = a.lr or 1e-3 * math.sqrt(members / steps_ep / 32)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=a.wd, fused=dev.type == "cuda")
    total, warm = a.epochs * steps_ep, a.warmup * steps_ep
    log = dict(args=vars(a), cfg=cfg, weights=sum(v.numel() for v in model.parameters()), steps_per_epoch=steps_ep,
               members_per_epoch=members, lr=lr, amp_bf16=amp, device=str(dev), epochs=[])
    start, step = 1, 0
    ck = os.path.join(a.out, "checkpoint.pt")
    if os.path.exists(ck):
        c = torch.load(ck, weights_only=False, map_location=dev)
        model.load_state_dict(c["model"]); opt.load_state_dict(c["opt"]); rng.bit_generator.state = c["rng"]
        gen.set_state(c["gen"].cpu()); start, step, log["epochs"] = c["epoch"] + 1, c["step"], c["epochs"]
        print(f"resume at epoch {start}", flush=True)
    print(f"{log['weights']} weights; {members} members an epoch in {steps_ep} steps; {a.epochs} epochs; lr {lr:.3e}; bf16 {amp}",
          flush=True)
    lossf = nn.BCEWithLogitsLoss()
    for ep in range(start, a.epochs + 1):
        te = time.time(); model.train(); tot = cnt = 0.0; bad = 0
        for k, n, idx, cidx in epoch_batches(pools, a.rows, rng, ep, a.copies, only):
            f = (step + 1) / warm if step < warm else 0.5 * (1 + math.cos(math.pi * min(1.0, (step - warm) / max(1, total - warm))))
            for pg in opt.param_groups:
                pg["lr"] = lr * f
            d, lab = take(pools[k][0][n], idx, cidx, dev)
            if a.mirror:
                m = len(idx)                              # the copies of a set are mirrored in the same way as the set
                st = gen.get_state(); parts = []
                for c in range(1 + a.copies):
                    gen.set_state(st)
                    q = {key: d[key][c * m:(c + 1) * m] for key in ("X", "y", "theta", "beta", "K")}
                    parts.append(mirror(q["X"], q["y"], q["theta"], q["beta"], q["K"], gen))
                for key, v in zip(("X", "y", "theta", "beta"), zip(*parts)):
                    d[key] = torch.cat(v)
            m = len(idx); nce = 0.0
            opt.zero_grad(set_to_none=True)
            if only and a.split and a.draws:
                loss = torch.zeros((), device=dev)
                for i, q in by_K(d):
                    u = torch.rand((len(i), n, a.draws), generator=gen, device=dev)
                    x = inputs_of(q, cfg, draws=u, steps=a.steps)
                    with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp):
                        o = forward_m(model, cfg, x).float()
                    part = draw_loss(o, a.draws, a.power).sum() / m
                    part.backward(); loss = loss + part.detach()
            else:
                if a.draws:
                    mis = torch.cat([lab > 0, torch.zeros(a.copies * m, dtype=torch.bool, device=dev)]); parts = []
                    for with_draws, k in ((True, mis), (False, ~mis)):
                        if not k.any():
                            continue
                        q = {key: v[k] for key, v in d.items()}
                        u = torch.rand((len(q["y"]), n, a.draws), generator=gen, device=dev) if with_draws else None
                        x = inputs_of(q, cfg, draws=u, steps=a.steps)
                        with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp):
                            o = forward_m(model, cfg, x).float()
                        if with_draws:
                            nce = draw_loss(o, a.draws, a.power).mean(); o = o[:, 0]
                        parts.append((k, o))
                    out = torch.zeros(len(mis), device=dev)
                    for k, o in parts:
                        out = out.masked_scatter(k, o)
                else:
                    x = inputs_of(d, cfg, gen=gen)
                    with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp):
                        out = forward_m(model, cfg, x)
                    out = out.float()
                target = torch.zeros_like(out); target[:m] = lab
                loss = a.bce * lossf(out, target) + a.nce * nce
                if a.pair and a.copies:
                    mis = lab > 0
                    if mis.any():
                        gap = out[m:].reshape(a.copies, m)[:, mis] - out[:m][mis][None, :]
                        loss = loss + a.pair * nn.functional.softplus(gap).mean()
                loss.backward()
            gn = nn.utils.clip_grad_norm_(model.parameters(), a.clip)
            lv, gv = torch.stack([loss.detach(), gn]).tolist()
            step += 1
            if math.isfinite(gv) and math.isfinite(lv):
                opt.step(); tot += lv * m; cnt += m
            else:
                bad += 1
        ev = {s: evaluate(model, cfg, g, dev, amp, a.rows, a.steps, a.wflip) for s, g in W.items()}
        sec = time.time() - te
        log["epochs"].append(dict(epoch=ep, train_loss=tot / cnt, w={s: dict(loss=v[0], auc=v[1], **v[2]) for s, v in ev.items()},
                                  seconds=sec, steps=step, skipped=bad))
        print(f"epoch {ep}/{a.epochs}: train {tot / cnt:.4f} " + " ".join(f"{s} {v[0]:.4f} AUC {v[1]:.4f}" + "".join(f" {k} {q:.3f}" for k, q in v[2].items()) for s, v in ev.items())
              + f" ({sec:.1f} s, step {step}{f', {bad} steps skipped' if bad else ''})", flush=True)
        torch.save(model.state_dict(), os.path.join(a.out, "last.pt"))
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), rng=rng.bit_generator.state, gen=gen.get_state(),
                        epoch=ep, step=step, epochs=log["epochs"]), ck + ".part")
        os.replace(ck + ".part", ck)
        log["total_seconds"] = time.time() - t_start
        with open(os.path.join(a.out, "train_log.json"), "w") as f:
            json.dump(log, f, indent=1)
    with open(os.path.join(a.out, "DONE"), "w") as f:
        json.dump(dict(epochs=a.epochs, steps=step, seconds=round(time.time() - t_start, 1)), f)
    print("done", flush=True)


if __name__ == "__main__":
    main()
