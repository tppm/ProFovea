from functools import partial
import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import cohen_kappa_score, mean_absolute_error, r2_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

PIRADS_MIN, PIRADS_MAX = 1, 5
PIRADS_BINARY_CUTOFFS = (3, 4)
ISUP_MIN, ISUP_MAX = 0, 5
ISUP_BINARY_CUTOFFS = (2, 3)
C_GRID = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0)
RIDGE_ALPHA_GRID = (1e5, 1e4, 1e3, 1e2, 1e1, 1.0)
SPLITS = ("train", "val", "test")
CV_FOLDS = 5


def fold_split(cv_tenths, fold):
    """Train/val/test of one CV fold: tenths 2k and 2k+1 test, the next tenth val, the other seven train.

    cv_tenths: (N,) `cv_tenth` column (`make_eval_splits`), 0..9 per study
    fold: 0..CV_FOLDS-1
    -> (N,) "train"/"val"/"test", None for studies without a tenth
    """
    names = ["train"] * 2 * CV_FOLDS
    names[2 * fold] = "test"
    names[2 * fold + 1] = "test"
    names[(2 * fold + 2) % len(names)] = "val"
    split = np.full(len(cv_tenths), None, dtype=object)
    for tenth, name in enumerate(names):
        split[cv_tenths == tenth] = name
    return split

def _to_device(item, device):
    if torch.is_tensor(item):
        return item.to(device)
    return {key: _to_device(value, device) for key, value in item.items()}


def _gland_pool(patch_tokens, seg, patch_size):
    """Average only the patch tokens whose patch overlaps the gland mask."""
    occupancy = torch.nn.functional.avg_pool3d(seg, tuple(patch_size))
    inside = (occupancy.flatten(2) > 0).to(patch_tokens.dtype).transpose(1, 2)
    if inside.shape[1] != patch_tokens.shape[1]:
        raise ValueError(
            f"gland mask pools to {inside.shape[1]} tokens but the encoder returned "
            f"{patch_tokens.shape[1]}; patch size {tuple(patch_size)} does not match this stem"
        )

    covered = inside.sum(dim=1)
    pooled = (patch_tokens * inside).sum(dim=1) / covered.clamp(min=1)
    missed = covered.squeeze(1) == 0
    pooled[missed] = patch_tokens[missed].mean(dim=1)
    return pooled, missed


@torch.no_grad()
def extract_features(model, loader, device, patch_size=None):
    """Reduce the frozen encoder's tokens to one embedding per study, under both poolings."""
    model.eval()
    cls_label = getattr(model, "CLS_LABEL", "cls")
    cls_feats, mean_feats, gland_feats, gland_missed, labels = [], [], [], [], []
    for batch in tqdm(loader, desc="features"):
        label = batch.pop("label")
        seg = batch.pop("seg", None)  # what remains is exactly the pathway's model input dict
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            # Both pathways return the first readout and the patch tokens separately, with the
            # register tokens already stripped out.
            cls_token, patch_tokens = model(
                _to_device(batch, device)
            )  # (B, hidden), (B, N, hidden)
        cls_feats.append(cls_token.float().cpu())
        mean_feats.append(patch_tokens.mean(dim=1).float().cpu())
        if seg is not None:
            pooled, missed = _gland_pool(patch_tokens.float(), seg.to(device), patch_size)
            gland_feats.append(pooled.cpu())
            gland_missed.append(missed.cpu())
        labels.append(label)

    cls_features = torch.cat(cls_feats).numpy()
    mean_features = torch.cat(mean_feats).numpy()
    features = {
        cls_label: cls_features,
        "mean": mean_features,
        f"mean_{cls_label}": np.concatenate([mean_features, cls_features], axis=1),
    }
    if gland_feats:
        features["gland"] = torch.cat(gland_feats).numpy()
        fell_back = int(torch.cat(gland_missed).sum())
        total = len(features["gland"])
        if fell_back:
            print(
                f"gland pooling: {fell_back}/{total} studies had no gland voxel inside the "
                "encoder's crop and fell back to mean pooling"
            )
        if fell_back == total:
            raise SystemExit(
                "every study fell back: the gland pooling is identical to mean pooling here. "
                "The crop is centred on the volume, not on the gland -- check preset.size against "
                "where the mask actually sits."
            )
    return features, torch.cat(labels).numpy()


class _MLPHead(torch.nn.Module):
    """Two-layer MLP probe head: Linear -> BatchNorm -> ReLU -> Linear.

    Source: ProFound's classification head.
    """

    def __init__(self, in_dim, out_dim, hidden_dim=256):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(in_dim, hidden_dim),
            torch.nn.BatchNorm1d(hidden_dim),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x):
        return self.net(x)


def _fit_mlp(
    train_features,
    train_targets,
    val_features,
    val_targets,
    task,
    out_dim=1,
    hidden_dim=256,
    lr=1e-3,
    weight_decay=1e-4,
    epochs=100,
    patience=10,
    batch_size=64,
    seed=0,
):
    """Train one MLP probe head on the train split, early-stopped on the val split's loss.

    Source: adapted from ProFound's classification training loop and its class-imbalance handling
    (`dataset/dataset_cls.py`'s `WeightedRandomSampler` over inverse class frequency).

    train_features, train_targets: (N, hidden) frozen embeddings and (N,) labels of the train split
    val_features, val_targets: the same for the val split
    task: "classification" (BCE-with-logits, batches resampled by inverse class frequency, which keeps
        BatchNorm statistics unbiased) or "regression" (MSE on the standardised target, full batch)
    epochs: maximum passes; patience: epochs without a val-loss improvement before stopping
    seed: seed of the sampler
    -> (head at its best val epoch, in eval mode, regression output in the target's units; scaler fit on train)
    """
    generator = torch.Generator().manual_seed(seed)
    batch_size = max(2, min(batch_size, len(train_targets)))

    scaler = StandardScaler().fit(train_features)
    x_fit = torch.tensor(scaler.transform(train_features), dtype=torch.float32)
    x_val = torch.tensor(scaler.transform(val_features), dtype=torch.float32)
    y_fit = torch.tensor(train_targets, dtype=torch.float32).unsqueeze(1)
    y_val = torch.tensor(val_targets, dtype=torch.float32).unsqueeze(1)

    sample_weights = None
    target_mean, target_std = 0.0, 1.0
    if task == "classification":
        loss_fn = torch.nn.BCEWithLogitsLoss()
        class_counts = np.bincount(train_targets.astype(int), minlength=2)
        class_weights = 1.0 / np.clip(class_counts, 1, None)
        sample_weights = torch.tensor(class_weights[train_targets.astype(int)])
    else:
        loss_fn = torch.nn.MSELoss()
        target_mean, target_std = y_fit.mean().item(), max(y_fit.std().item(), 1e-6)
        y_fit = (y_fit - target_mean) / target_std
        y_val = (y_val - target_mean) / target_std

    head = _MLPHead(train_features.shape[1], out_dim, hidden_dim)
    optimizer = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)

    steps_per_epoch = max(1, len(x_fit) // batch_size) if sample_weights is not None else 1

    best_val_loss, best_state, patience_left = float("inf"), None, patience
    for _ in range(epochs):
        head.train()
        if sample_weights is not None:
            for _ in range(steps_per_epoch):
                batch = torch.multinomial(sample_weights, batch_size, True, generator=generator)
                optimizer.zero_grad()
                loss_fn(head(x_fit[batch]), y_fit[batch]).backward()
                optimizer.step()
        else:
            optimizer.zero_grad()
            loss_fn(head(x_fit), y_fit).backward()
            optimizer.step()

        head.eval()
        with torch.no_grad():
            val_loss = loss_fn(head(x_val), y_val).item()
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.clone() for k, v in head.state_dict().items()}
            patience_left = patience
        else:
            patience_left -= 1
            if patience_left == 0:
                break

    head.load_state_dict(best_state)
    head.eval()
    if task == "regression":
        with torch.no_grad():
            head.net[-1].weight.mul_(target_std)
            head.net[-1].bias.mul_(target_std).add_(target_mean)
    return head, scaler


def _binary_metrics(scores, preds, cutoff):
    """Binarised ordinal metrics for `score >= cutoff`, thresholding the continuous prediction.

    scores: (N,) integer ordinal scores
    preds: (N,) continuous test predictions
    cutoff: lowest PI-RADS level counted as positive
    -> dict of auroc/sensitivity/specificity/balanced accuracy, each suffixed `_ge{cutoff}`
    """
    truth = scores >= cutoff
    predicted_positive = preds >= cutoff - 0.5
    sensitivity = float(predicted_positive[truth].mean())
    specificity = float((~predicted_positive[~truth]).mean())
    return {
        f"auroc_ge{cutoff}": float(roc_auc_score(truth, preds)),
        f"sens_ge{cutoff}": sensitivity,
        f"spec_ge{cutoff}": specificity,
        f"balacc_ge{cutoff}": (sensitivity + specificity) / 2,
    }


def _ordinal_metrics(
    scores, preds, pirads_min=PIRADS_MIN, level_max=PIRADS_MAX, binary_cutoffs=PIRADS_BINARY_CUTOFFS,
    pred_levels=None,
):
    """Ordinal metrics shared by every ordinal probe, given test predictions.

    Alongside the level metrics, the score is binarised at each of `binary_cutoffs`
    so a probe whose rounded predictions pile up on one level is still readable.

    pirads_min: lowest level of the task; binary cutoffs at or below it are skipped
    level_max: highest level of the task
    binary_cutoffs: lowest level counted as positive, one binarisation each
    pred_levels: (N,) decoded levels for the level metrics (CORAL), or None to clip and round `preds`
    """
    rounded = np.clip(preds, pirads_min, level_max).round().astype(int)
    if pred_levels is not None:
        rounded = pred_levels
    levels = list(range(pirads_min, level_max + 1))
    metrics = {
        "qwk": cohen_kappa_score(scores, rounded, weights="quadratic", labels=levels),
        "mae": mean_absolute_error(scores, preds),
        "exact_acc": float((rounded == scores).mean()),
        "within1_acc": float((np.abs(rounded - scores) <= 1).mean()),
        "spearman": float(spearmanr(scores, preds).statistic),
        "pred_std": float(preds.std()),
    }
    for cutoff in binary_cutoffs:
        if cutoff > pirads_min:
            metrics.update(_binary_metrics(scores, preds, cutoff))
    return metrics


def _regression_metrics(targets, preds):
    """Continuous-target metrics shared by the ridge and MLP probes, given test predictions."""
    return {
        "r2": float(r2_score(targets, preds)),
        "mae": mean_absolute_error(targets, preds),
        "spearman": float(spearmanr(targets, preds).statistic),
        "pred_std": float(preds.std()),
    }


class CoralHead(torch.nn.Module):
    """Ordinal head sharing one projection across cutoffs, each with its own bias.

    Source:  Adapted from `CoralLayer` in Raschka-research-group/coral-pytorch.

    in_dim: pooled embedding width
    num_cutoffs: PIRADS_MAX - PIRADS_MIN
    """

    def __init__(self, in_dim, num_cutoffs, preinit_bias=True):
        super().__init__()
        self.shared = torch.nn.Linear(in_dim, 1, bias=False)
        if preinit_bias:
            self.bias = torch.nn.Parameter(
                torch.arange(num_cutoffs, 0, -1).float() / num_cutoffs
            )
        else:
            self.bias = torch.nn.Parameter(torch.zeros(num_cutoffs))

    def forward(self, x):
        return self.shared(x) + self.bias


def _train_coral_head(x, levels, weights, penalty):
    """Minimise the weighted CORAL loss plus `penalty` * ||w||^2 with full-batch L-BFGS.

    x: (N, hidden) standardised features
    levels: (N, num_cutoffs) from `coral_levels`
    weights: (N,) per-example loss weights
    penalty: L2 strength on the shared projection
    -> trained `CoralHead`
    """
    head = CoralHead(x.shape[1], levels.shape[1])
    optimizer = torch.optim.LBFGS(head.parameters(), lr=1, max_iter=500, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        per_example = coral_loss(head(x), levels, reduction=None)
        loss = (weights * per_example).mean() + penalty * head.shared.weight.square().sum()
        loss.backward()
        return loss

    optimizer.step(closure)
    return head


def _fit_coral(features, targets, num_cutoffs, c):
    """Fit a linear `CoralHead` on the train split, each level weighted by its inverse frequency.

    features: (N, hidden) frozen embeddings of the train split
    targets: (N,) integer levels 0..num_cutoffs
    num_cutoffs: number of CORAL cutoffs
    c: L2 strength as sklearn's C, the summed loss times C plus ||w||^2 / 2, i.e. the mean loss plus ||w||^2 / (2 C N)
    -> (trained head, fitted scaler)
    """
    class_counts = np.bincount(targets, minlength=num_cutoffs + 1)
    class_weights = len(targets) / ((num_cutoffs + 1) * np.clip(class_counts, 1, None))
    weights = torch.tensor(class_weights[targets], dtype=torch.float32)
    levels = coral_levels(torch.tensor(targets, dtype=torch.long), 0, num_cutoffs)
    penalty = 1 / (2 * c * len(targets))

    scaler = StandardScaler().fit(features)
    x = torch.tensor(scaler.transform(features), dtype=torch.float32)
    head = _train_coral_head(x, levels, weights, penalty)
    head.eval()
    return head, scaler


def coral_levels(scores, pirads_min=PIRADS_MIN, pirads_max=PIRADS_MAX):
    """Integer PIRADS scores as CORAL's extended binary vectors.

    scores: (N,) integer PIRADS scores in pirads_min..pirads_max
    -> (N, pirads_max - pirads_min) float, entry k is 1.0 if score > pirads_min + k
    """
    cutoffs = torch.arange(pirads_min, pirads_max, device=scores.device)
    return (scores.unsqueeze(1) > cutoffs).float()


def coral_loss(logits, levels, reduction="mean"):
    """CORAL loss: summed binary cross-entropy across cutoffs, from logits directly.

    Source: `coral_loss` in Raschka-research-group/coral-pytorch.

    logits: (N, num_cutoffs) from `CoralHead`
    levels: (N, num_cutoffs) from `coral_levels`
    -> scalar loss ("mean"/"sum") or (N,) per-example loss (reduction=None)
    """
    log_sigmoid = torch.nn.functional.logsigmoid(logits)
    per_cutoff = log_sigmoid * levels + (log_sigmoid - logits) * (1 - levels)
    per_example = -per_cutoff.sum(dim=1)
    if reduction == "mean":
        return per_example.mean()
    if reduction == "sum":
        return per_example.sum()
    return per_example


def coral_expected_score(logits, pirads_min=PIRADS_MIN):
    """Decode CORAL logits to a continuous PIRADS score, on the same scale as every other probe.

    logits: (N, num_cutoffs) from `CoralHead`
    -> (N,) expected score
    """
    return pirads_min + torch.sigmoid(logits).sum(dim=1)


def _fit_best_on_val(fit, predict, val_score, grid, features, targets, train_idx, val_idx):
    """Fit one probe per penalty on the train split and keep the one whose val predictions score highest.

    fit: (penalty, train features, train targets) -> fitted probe
    predict: (probe, features) -> predictions
    val_score: (val targets, val predictions) -> score, higher is better; a tie keeps the earlier penalty
    grid: penalties to try, strongest regularisation first
    -> (best penalty, its fitted probe)
    """
    best_score, best_penalty, best_probe = -np.inf, None, None
    for penalty in grid:
        probe = fit(penalty, features[train_idx], targets[train_idx])
        score = val_score(targets[val_idx], predict(probe, features[val_idx]))
        if score > best_score:
            best_score, best_penalty, best_probe = score, penalty, probe
    return best_penalty, best_probe


def _fit_logistic(c, features, labels):
    """Balanced L2 logistic regression on standardised features, at sklearn's `c`."""
    probe = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=2000, class_weight="balanced"))
    probe.fit(features, labels)
    return probe


def _fit_ridge(alpha, features, targets):
    """Ridge regression on standardised features, at `alpha`."""
    probe = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
    probe.fit(features, targets)
    return probe


def _coral_predict(probe, features, level_min):
    """(expected levels, CORAL levels) of a `_fit_coral` probe.

    Source: label decoding as `proba_to_label` in Raschka-research-group/coral-pytorch.
    """
    head, scaler = probe
    x = torch.tensor(scaler.transform(features), dtype=torch.float32)
    with torch.no_grad():
        logits = head(x)
    expected = coral_expected_score(logits, level_min).numpy()
    levels = (level_min + (logits > 0).sum(dim=1)).numpy()
    return expected, levels


def _mlp_predict(head, scaler, features):
    """Raw output of a `_fit_mlp` head on unscaled features."""
    x = torch.tensor(scaler.transform(features), dtype=torch.float32)
    with torch.no_grad():
        output = head(x).squeeze(1)
    return output.numpy()


def linear_probe(features, labels, split):
    """Balanced L2 logistic csPCa probe: C from `C_GRID` picked by val AUROC, scored on test.

    features: (N, hidden) frozen embeddings from `extract_features`
    labels: (N,) integer 0/1 targets
    split: (N,) "train"/"val"/"test" per study
    -> (metrics dict, (n_test,) test P(csPCa))
    """
    train_idx, val_idx, test_idx = (np.flatnonzero(split == name) for name in SPLITS)
    predict = lambda probe, x: probe.predict_proba(x)[:, 1]
    best_c, probe = _fit_best_on_val(_fit_logistic, predict, roc_auc_score, C_GRID, features, labels, train_idx, val_idx)
    test_probs = predict(probe, features[test_idx])
    return {"auroc": float(roc_auc_score(labels[test_idx], test_probs)), "penalty": best_c}, test_probs


def mlp_probe(features, labels, split, seed=0):
    """MLP csPCa probe head (`_fit_mlp`), early-stopped on val, scored on test, ProFound-style.

    -> (metrics dict, (n_test,) test P(csPCa))
    """
    train_idx, val_idx, test_idx = (np.flatnonzero(split == name) for name in SPLITS)
    targets = labels.astype("float32")
    head, scaler = _fit_mlp(
        features[train_idx], targets[train_idx], features[val_idx], targets[val_idx], task="classification", seed=seed
    )
    test_probs = 1 / (1 + np.exp(-_mlp_predict(head, scaler, features[test_idx])))
    return {"auroc": float(roc_auc_score(labels[test_idx], test_probs))}, test_probs


def ordinal_mlp_probe(features, scores, split, seed=0, pirads_min=PIRADS_MIN):
    """MLP regression of the ordinal PI-RADS score (`_fit_mlp`), early-stopped on val, scored on test.

    -> (metrics dict, (n_test,) test continuous PI-RADS predictions)
    """
    train_idx, val_idx, test_idx = (np.flatnonzero(split == name) for name in SPLITS)
    targets = scores.astype("float32")
    head, scaler = _fit_mlp(
        features[train_idx], targets[train_idx], features[val_idx], targets[val_idx], task="regression", seed=seed
    )
    test_preds = _mlp_predict(head, scaler, features[test_idx])
    return _ordinal_metrics(scores[test_idx], test_preds, pirads_min), test_preds


def regression_probe(features, targets, split):
    """Ridge readout of a continuous target (age, in years): alpha from `RIDGE_ALPHA_GRID` picked by val R², scored on test.

    -> (metrics dict, (n_test,) test predictions)
    """
    train_idx, val_idx, test_idx = (np.flatnonzero(split == name) for name in SPLITS)
    predict = lambda probe, x: probe.predict(x)
    best_alpha, probe = _fit_best_on_val(
        _fit_ridge, predict, r2_score, RIDGE_ALPHA_GRID, features, targets, train_idx, val_idx
    )
    test_preds = predict(probe, features[test_idx]).astype("float32")
    metrics = _regression_metrics(targets[test_idx], test_preds)
    metrics["penalty"] = best_alpha
    return metrics, test_preds


def regression_mlp_probe(features, targets, split, seed=0):
    """MLP regression of a continuous target (`_fit_mlp`), early-stopped on val, scored on test.

    -> (metrics dict, (n_test,) test predictions)
    """
    train_idx, val_idx, test_idx = (np.flatnonzero(split == name) for name in SPLITS)
    targets = targets.astype("float32")
    head, scaler = _fit_mlp(
        features[train_idx], targets[train_idx], features[val_idx], targets[val_idx], task="regression", seed=seed
    )
    test_preds = _mlp_predict(head, scaler, features[test_idx])
    return _regression_metrics(targets[test_idx], test_preds), test_preds


def coral_probe(
    features, scores, split, level_min=ISUP_MIN, level_max=ISUP_MAX, binary_cutoffs=ISUP_BINARY_CUTOFFS,
):
    """Linear CORAL readout of an ordinal level (PI-RADS or ISUP): C from `C_GRID` picked by val QWK, scored on test.

    The level is CORAL's own decoding, `level_min` plus the number of cutoffs with probability above 0.5;
    the expected level feeds the threshold-free metrics.

    scores: (N,) integer levels in level_min..level_max
    split: (N,) "train"/"val"/"test" per study
    level_min/level_max: level range of the task, e.g. ISUP from 1 = cancers only
    binary_cutoffs: lowest level counted as positive, one binarisation each
    -> (metrics dict, (n_test,) test expected levels, (n_test,) test CORAL levels)
    """
    train_idx, val_idx, test_idx = (np.flatnonzero(split == name) for name in SPLITS)
    num_cutoffs = level_max - level_min
    fit = lambda c, x, y: _fit_coral(x, y - level_min, num_cutoffs, c)
    predict_levels = lambda probe, x: _coral_predict(probe, x, level_min)[1]
    val_qwk = lambda truth, levels: cohen_kappa_score(
        truth, levels, weights="quadratic", labels=list(range(level_min, level_max + 1))
    )
    best_c, probe = _fit_best_on_val(fit, predict_levels, val_qwk, C_GRID, features, scores, train_idx, val_idx)
    test_preds, test_levels = _coral_predict(probe, features[test_idx], level_min)
    metrics = _ordinal_metrics(scores[test_idx], test_preds, level_min, level_max, binary_cutoffs, test_levels)
    metrics["penalty"] = best_c
    return metrics, test_preds, test_levels


TASK_PROBES = {
    "cspca": {"linear": linear_probe, "mlp": mlp_probe},
    "pirads": {
        "mlp": ordinal_mlp_probe,
        "coral": partial(coral_probe, level_max=PIRADS_MAX, binary_cutoffs=PIRADS_BINARY_CUTOFFS),
    },
    "age": {"linear": regression_probe, "mlp": regression_mlp_probe},
    "isup": {"coral": coral_probe},
}
