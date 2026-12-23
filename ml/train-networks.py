"""Step 3: compare gradient boosting, a small CNN and BIOT on the 8 side channels.

    python ml/train-networks.py --model boosting
    python ml/train-networks.py --model cnn
    python ml/train-networks.py --model biot
    python ml/train-networks.py --model boosting+biot     (averages two finished models)

Run prepare-signals.py first. The networks need a graphics card, for example on Google Colab.

The 18 children are split into 5 groups, the same for every model. Each group is tested by
a model trained only on the other four. The alarm level is also chosen on those four: each
of them is scored by a model that saw neither it nor the test group. That takes 15
trainings per model. Finished ones are kept in data/scores/, so a stopped run carries on.
"""
import argparse
import time
from itertools import combinations
from types import SimpleNamespace

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

import train
from features import FEATURES, WINDOW
from layouts import ALL_18, FINAL_PATIENTS, LAYOUTS
from recordings import DATA

SCORES = DATA / "scores"
SIGNALS = DATA / "signals"
GROUPS = 5
RATE = 200       # samples per second in data/signals/
LENGTH = 10      # seconds the networks look at
STEP = WINDOW * RATE
NORMAL_PER_SEIZURE = 5  # normal windows per seizure window, drawn again for every epoch
MAX_PER_SEIZURE = 60    # so that one very long seizure does not dominate


def make_groups(recordings):
    """Split the children into groups with similar numbers of seizures."""
    seizures = {}
    for r in recordings:
        seizures[r.child] = seizures.get(r.child, 0) + len(r.seizures)
    groups = [[] for _ in range(GROUPS)]
    most = -(-len(seizures) // GROUPS)
    for child in sorted(seizures, key=lambda c: (-seizures[c], c)):
        free = [g for g in groups if len(g) < most]
        min(free, key=lambda g: sum(seizures[c] for c in g)).append(child)
    return groups


def boosting_learner(recordings, seed):
    args = SimpleNamespace(model="boosting")
    channels = [ALL_18.index(c) for c in LAYOUTS["sides8"]]
    for r in recordings:
        r.inputs = train.model_inputs(r, channels, "boosting")

    def learn(train_on, test_on):
        return train.predict(train.fit(train_on, args, seed), test_on, smooth=1)

    return learn


def network_learner(recordings, name, seed):
    import torch

    from networks import NETWORKS

    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp = device == "cuda"
    mirror = torch.tensor([4, 5, 6, 7, 0, 1, 2, 3], device=device)
    span = torch.arange(LENGTH * RATE, device=device)

    # Keep every signal on the graphics card, one after the other.
    sizes = [np.load(SIGNALS / f"{r.name}.npy", mmap_mode="r").shape[1] for r in recordings]
    first = torch.tensor(np.concatenate([[0], np.cumsum(sizes)[:-1]]), device=device)
    data = torch.empty((8, sum(sizes)), dtype=torch.int16, device=device)
    level = torch.empty((len(recordings), 8), device=device)
    for i, r in enumerate(recordings):
        x = np.load(SIGNALS / f"{r.name}.npy")
        data[:, first[i]:first[i] + sizes[i]] = torch.from_numpy(x).to(device)
        usual = 1.48 * np.median(np.abs(x[:, ::7].astype(np.float32)), axis=1)
        level[i] = torch.from_numpy(np.maximum(usual, 10.0))  # at least 1 microvolt
        r.index, r.samples = i, sizes[i]

    def windows(index, end):
        """The 10 seconds up to `end`. At the very start of a recording, its first 10 seconds."""
        start = first[index] + (end - LENGTH * RATE).clamp(min=0)
        return data[:, start[:, None] + span].permute(1, 0, 2).float(), level[index]

    def seizure_windows(rs):
        """One window per second of seizure, as [recording, end sample], per seizure."""
        out = []
        for r in rs:
            for s, e in r.seizures:
                ends = np.arange(s + 2, e + 3) * RATE
                ends = ends[ends <= r.samples]
                out.append(np.stack([np.full(len(ends), r.index), ends], 1))
        return out

    def learn(train_on, test_on):
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        net = NETWORKS[name]().to(device)
        seizures = seizure_windows(train_on)
        normal = np.concatenate([np.stack([np.full(r.normal.sum(), r.index),
                                           (np.flatnonzero(r.normal) + 1) * STEP], 1)
                                 for r in train_on])

        batch = 256
        per_epoch = sum(min(len(s), MAX_PER_SEIZURE) for s in seizures) * (1 + NORMAL_PER_SEIZURE)
        steps = net.epochs * (per_epoch // batch)
        optimizer = torch.optim.AdamW(
            [{"params": getattr(net, part).parameters(), "lr": rate}
             for part, rate in net.rates.items()]
            + ([] if "encoder" in net.rates else [{"params": net.body.parameters(), "lr": 1e-3}]),
            weight_decay=1e-2)
        schedule = torch.optim.lr_scheduler.OneCycleLR(
            optimizer, [g["lr"] for g in optimizer.param_groups], total_steps=steps, pct_start=0.2)
        scaler = torch.amp.GradScaler(enabled=amp)
        net.train()
        losses = []
        for _ in range(net.epochs):
            yes = np.concatenate([s[rng.permutation(len(s))[:MAX_PER_SEIZURE]] for s in seizures])
            no = normal[rng.choice(len(normal), len(yes) * NORMAL_PER_SEIZURE, replace=False)]
            no[:, 1] -= rng.integers(0, STEP, len(no))
            rows = np.concatenate([yes, no])
            wanted = np.arange(len(rows)) < len(yes)
            order = rng.permutation(len(rows))
            for b in range(per_epoch // batch):
                take = order[b * batch:(b + 1) * batch]
                x, size = windows(*torch.from_numpy(rows[take]).to(device).T)
                y = torch.from_numpy(wanted[take]).to(device).float()
                # Small random changes, so the network cannot memorise the children.
                flip = torch.rand(len(x), device=device) < 0.5  # swap left and right
                x[flip], size[flip] = x[flip][:, mirror], size[flip][:, mirror]
                x *= torch.exp(0.2 * torch.randn(len(x), 1, 1, device=device))
                x *= torch.rand(len(x), 8, 1, device=device) > 0.1  # a loose electrode
                with torch.autocast(device, dtype=torch.float16, enabled=amp):
                    out = net(x, size)
                loss = torch.nn.functional.binary_cross_entropy_with_logits(out.float(), y)
                optimizer.zero_grad()
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                schedule.step()
                losses.append(loss.detach())
        print(f"    loss {torch.stack(losses[:20]).mean():.3f} to "
              f"{torch.stack(losses[-50:]).mean():.3f}", flush=True)

        net.eval()
        scores = []
        with torch.no_grad(), torch.autocast(device, dtype=torch.float16, enabled=amp):
            for r in test_on:
                ends = torch.arange(1, len(r.y) + 1, device=device) * STEP
                index = torch.full_like(ends, r.index)
                scores.append(torch.cat([
                    torch.sigmoid(net(*windows(index[a:a + 512], ends[a:a + 512])).float())
                    for a in range(0, len(ends), 512)]).cpu().numpy())
        return scores

    return learn


def score_file(model, seed, left_out):
    return SCORES / f"{model}-seed{seed}-without-{'-'.join(str(g + 1) for g in left_out)}.npz"


def make_scores(model, recordings, groups, seed):
    """Train every model that is needed, skipping the ones that are already saved."""
    jobs = [*combinations(range(GROUPS), 2), *((g,) for g in range(GROUPS))]
    if all(score_file(model, seed, j).exists() for j in jobs):
        return
    make = boosting_learner if model == "boosting" else network_learner
    learn = make(recordings, seed) if model == "boosting" else make(recordings, model, seed)
    start = time.time()
    for i, left_out in enumerate(jobs, 1):
        out = score_file(model, seed, left_out)
        if out.exists():
            continue
        children = {c for g in left_out for c in groups[g]}
        test_on = [r for r in recordings if r.child in children]
        scores = learn([r for r in recordings if r.child not in children], test_on)
        tmp = out.with_suffix(".tmp")
        with open(tmp, "wb") as f:
            np.savez(f, **{r.name: s.astype(np.float32) for r, s in zip(test_on, scores)})
        tmp.replace(out)
        print(f"  {model}: {i}/{len(jobs)} trained, {(time.time() - start) / 60:.1f} minutes",
              flush=True)


def load_scores(models, seed, left_out, recordings):
    """Smoothed scores, averaged (as log odds) when there is more than one model."""
    total = {r.name: 0 for r in recordings}
    for model in models:
        with np.load(score_file(model, seed, left_out)) as f:
            for r in recordings:
                p = np.clip(f[r.name].astype(np.float64), 1e-7, 1 - 1e-7)
                total[r.name] = total[r.name] + np.log(p / (1 - p)) / len(models)
    smooth = train.SMOOTH["boosting"]
    return [np.convolve(np.pad(1 / (1 + np.exp(-total[r.name])), (smooth - 1, 0), mode="edge"),
                        np.ones(smooth) / smooth, "valid") for r in recordings]


def evaluate(models, recordings, groups, seed, target):
    rows = []
    for test in range(GROUPS):
        held, scores = [], []
        for other in range(GROUPS):
            if other != test:
                inner = [r for r in recordings if r.child in groups[other]]
                held += inner
                scores += load_scores(models, seed, tuple(sorted((test, other))), inner)
        levels = np.unique(np.quantile(np.concatenate(scores), 1 - np.geomspace(1e-4, 0.1, 80)))
        level = train.choose_level(held, scores, target, levels)
        for child in groups[test]:
            rs = [r for r in recordings if r.child == child]
            ss = load_scores(models, seed, (test,), rs)
            counts = [train.count_alarms(r, s, level) for r, s in zip(rs, ss)]
            y, s = np.concatenate([r.y for r in rs]), np.concatenate(ss)
            rows.append({
                "child": child, "group": test + 1, "seed": seed, "level": level,
                "seizures": sum(len(r.seizures) for r in rs), "caught": sum(c for c, _ in counts),
                "false_alarms": sum(f for _, f in counts), "hours": sum(r.hours for r in rs),
                "auroc": roc_auc_score(y, s), "auprc": average_precision_score(y, s)})
    return pd.DataFrame(rows).sort_values("child")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True, help="boosting, cnn, biot, or two joined by +")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--target", type=float, default=1.0,
                        help="false alarms per hour to aim for when choosing the alarm level")
    args = parser.parse_args()
    models = args.model.split("+")
    if set(models) - {"boosting", "cnn", "biot"}:
        raise SystemExit("--model must be boosting, cnn, biot, or a mix such as boosting+biot")

    recordings = [train.Recording(p) for p in sorted(FEATURES.glob("*.npz"))
                  if p.stem[:5] not in FINAL_PATIENTS]
    groups = make_groups(recordings)
    if min(map(len, groups)) == 0:
        raise SystemExit("Not enough children. Run python ml/prepare-signals.py first.")
    print(f"Model: {args.model}, 8 side channels\nTesting on {sum(map(len, groups))} children, "
          f"{sum(len(r.seizures) for r in recordings)} seizures, "
          f"{sum(r.hours for r in recordings):.0f} hours", flush=True)
    for i, g in enumerate(groups, 1):
        print(f"  Group {i}: {', '.join(sorted(g))}")

    SCORES.mkdir(exist_ok=True)
    for model in models:
        make_scores(model, recordings, groups, args.seed)

    rows = evaluate(models, recordings, groups, args.seed, args.target)
    train.RESULTS.mkdir(exist_ok=True)
    out = train.RESULTS / f"five-groups-{args.model.replace('+', '-and-')}-seed{args.seed}.csv"
    rows.round(4).to_csv(out, index=False)
    print("\n" + rows[["child", "seizures", "caught", "false_alarms", "hours", "auprc"]]
          .round(2).to_string(index=False))
    print(f"\n{args.model}: caught {rows.caught.sum()} of {rows.seizures.sum()} seizures "
          f"({100 * rows.caught.sum() / rows.seizures.sum():.1f}%), "
          f"{rows.false_alarms.sum() / rows.hours.sum():.2f} false alarms per hour, "
          f"average AUPRC {rows.auprc.mean():.2f}")
    print(f"Saved to ml/results/{out.name}")


if __name__ == "__main__":
    main()
