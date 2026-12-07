import logging
from argparse import ArgumentParser
from calendar import isleap
from csv import DictReader
from datetime import date
from math import cos, exp, log, pi, sqrt
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


# Select the same features for training, testing, and plotting.
# CSV examples: "max (temperature)", "min (humidity)", "power".
# "temp_range" is computed as max (temperature) - min (temperature).
# "season_cos" encodes proximity to August 1 on an annual cycle.
FEATURES = ["avg (temperature)", "max (temperature)", "avg (humidity)"]

# None uses the class proportions in training.csv.
# Use {0: 0.5, 1: 0.5} to compare equal class priors.
CLASS_PRIORS = {0: 0.9, 1: 0.1}
VAR_SMOOTHING = 0.0
MIN_VARIANCE = 1e-9

# Raw instances use the same field order and types as bayes.py.
RAW_FIELDS = {
    "date": str,
    "avg (temperature)": float,
    "max (temperature)": float,
    "min (temperature)": float,
    "avg (humidity)": float,
    "max (humidity)": int,
    "min (humidity)": int,
    "power": float,
}
SUPPORTED_FEATURES = (*tuple(RAW_FIELDS)[1:], "temp_range", "season_cos")
FEATURE_CANDIDATES = list(SUPPORTED_FEATURES)
# Class 1 prior must be between 0 and 1. Smoothing must be nonnegative.
PRIOR_GRID = (0.05, 0.10, 0.15, 0.20, 0.35, 0.50)
SMOOTHING_GRID = (0.0, 0.01, 0.05, 0.15, 0.35, 1.0)
CV_FOLDS = 5

SCRIPT_DIR = Path(__file__).resolve().parent
PLOT_PATH = SCRIPT_DIR / "gaussian_distributions.png"
TUNING_PLOT_PATH = SCRIPT_DIR / "hyperparameter_tuning.png"


def encode_season(date_text):
    day = date.fromisoformat(date_text.strip())
    days_from_august = (day - date(day.year, 8, 1)).days
    days_in_year = 366 if isleap(day.year) else 365
    return cos(2 * pi * days_from_august / days_in_year)


def extract_features(instance, features):
    values = dict(zip(RAW_FIELDS, instance, strict=True))
    if "temp_range" in features:
        values["temp_range"] = values["max (temperature)"] - values["min (temperature)"]
    if "season_cos" in features:
        values["season_cos"] = encode_season(values["date"])
    return [values[feature] for feature in features]


def prepare_training_rows(instances, labels, features):
    unknown = set(features) - set(SUPPORTED_FEATURES)
    if not features or unknown:
        raise ValueError(f"Select features from {SUPPORTED_FEATURES}. Unknown: {sorted(unknown)}.")
    return [
        extract_features(instance, features) + [label]
        for instance, label in zip(instances, labels, strict=True)
    ]


def separate_by_class(dataset):
    separated = {0: [], 1: []}
    for row in dataset:
        separated[row[-1]].append(row[:-1])
    return separated


def sample_variance(values, avg):
    return sum((value - avg) ** 2 for value in values) / max(len(values) - 1, 1)


def summarize_dataset(rows, variance_offsets=None):
    summaries = []
    for index, column in enumerate(zip(*rows)):
        avg = sum(column) / len(column)
        # Keep the original sample variance (n - 1) and guard against zero variance.
        variance = sample_variance(column, avg)
        if variance_offsets is not None:
            variance += variance_offsets[index]
        summaries.append((avg, sqrt(max(variance, MIN_VARIANCE))))
    return summaries


def summarize_by_class(dataset, smoothing=0.0):
    if smoothing < 0:
        raise ValueError("Variance smoothing must be nonnegative.")
    grouped = separate_by_class(dataset)
    if not all(grouped.values()):
        raise ValueError("Training data must contain both class 0 and class 1.")

    variance_offsets = None
    if smoothing:
        # Scale the offset by each feature's variance in the fit data.
        variance_offsets = [
            smoothing * sample_variance(column, sum(column) / len(column))
            for column in zip(*(row[:-1] for row in dataset))
        ]
    summaries = {
        label: summarize_dataset(rows, variance_offsets)
        for label, rows in grouped.items()
    }
    counts = {label: len(rows) for label, rows in grouped.items()}
    return summaries, counts


def get_class_priors(counts):
    if CLASS_PRIORS is None:
        total = sum(counts.values())
        return {label: count / total for label, count in counts.items()}

    if set(CLASS_PRIORS) != set(counts) or any(
        prior <= 0 for prior in CLASS_PRIORS.values()
    ) or abs(sum(CLASS_PRIORS.values()) - 1) > 1e-9:
        raise ValueError("CLASS_PRIORS must give both labels positive probabilities summing to 1.")
    return CLASS_PRIORS


def gaussian_log_density(value, avg, stdev):
    return -0.5 * ((value - avg) / stdev) ** 2 - log(sqrt(2 * pi) * stdev)


def gaussian_log_likelihood(features, stats):
    return sum(
        gaussian_log_density(value, avg, stdev)
        for value, (avg, stdev) in zip(features, stats)
    )


def confusion_counts(actual, predicted):
    tn = fp = fn = tp = 0
    for answer, prediction in zip(actual, predicted):
        if prediction == 1:
            if answer == 1:
                tp += 1
            else:
                fp += 1
        elif answer == 1:
            fn += 1
        else:
            tn += 1

    return tn, fp, fn, tp


def class_one_f1(tp, fp, fn):
    denominator = 2 * tp + fp + fn
    return 2 * tp / denominator if denominator else 0.0


def make_week_folds(instances, rows, n_folds):
    if n_folds < 2:
        raise ValueError("Cross-validation needs at least two folds.")
    groups = [[] for _ in range(n_folds)]
    for instance, row in zip(instances, rows, strict=True):
        day = date.fromisoformat(instance[0].strip())
        week = (day.toordinal() - 1) // 7
        groups[week % n_folds].append(row)
    if not all(groups):
        raise ValueError("Not enough weeks to populate every validation fold.")
    return [
        ([row for index, group in enumerate(groups) if index != fold for row in group],
         validation)
        for fold, validation in enumerate(groups)
    ]


def evaluate_grid(folds, indices):
    fit_data = [
        ([[row[i] for i in indices] + [row[-1]] for row in training],
         [([row[i] for i in indices], row[-1]) for row in validation])
        for training, validation in folds
    ]
    actual = [label for _, validation in fit_data for _, label in validation]
    scores = {}

    for smoothing in SMOOTHING_GRID:
        log_likelihood_ratios = []
        for training, validation in fit_data:
            summaries, _ = summarize_by_class(training, smoothing)
            log_likelihood_ratios.extend(
                gaussian_log_likelihood(features, summaries[1])
                - gaussian_log_likelihood(features, summaries[0])
                for features, _ in validation
            )
        # Changing the prior only changes the decision threshold on the log ratio.
        for prior in PRIOR_GRID:
            threshold = log(1 - prior) - log(prior)
            predictions = [int(ratio > threshold) for ratio in log_likelihood_ratios]
            _, fp, fn, tp = confusion_counts(actual, predictions)
            scores[prior, smoothing] = class_one_f1(tp, fp, fn)
    return scores


def select_features(folds, candidates):
    selected = ()
    remaining = list(range(len(candidates)))
    history = []

    # Try every possible addition at each step. Keep the best size along the path.
    while remaining:
        best_grid = None
        best_score = -1.0
        for candidate in remaining:
            grid = evaluate_grid(folds, (*selected, candidate))
            settings = max(grid, key=grid.get)
            if grid[settings] > best_score:
                best_candidate, best_settings = candidate, settings
                best_grid, best_score = grid, grid[settings]
        selected = (*selected, best_candidate)
        remaining.remove(best_candidate)
        history.append((selected, best_settings, best_score, best_grid))
        prior, smoothing = best_settings
        logging.info(
            "  %2d  + %-18s  F1=%.4f  prior=%g  smoothing=%g",
            len(selected), candidates[best_candidate], best_score, prior, smoothing,
        )

    # max keeps the first entry on ties, which is the smaller feature subset.
    best_index = max(range(len(history)), key=lambda i: history[i][2])
    return history, best_index


def plot_tuning(history, best_index, output_path, training_name):
    _, best_settings, best_score, grid = history[best_index]
    best_prior, best_smoothing = best_settings
    figure, (tuning, selection) = plt.subplots(1, 2, figsize=(11, 4.7), layout="constrained")
    figure.suptitle(f"Gaussian Naive Bayes model selection on {training_name}", fontsize=15)

    values = [[grid[prior, smoothing] for prior in PRIOR_GRID] for smoothing in SMOOTHING_GRID]
    heatmap = tuning.imshow(values, cmap="Blues", aspect="auto", vmin=0, vmax=1)
    tuning.set_xticks(range(len(PRIOR_GRID)), [f"{value:g}" for value in PRIOR_GRID])
    tuning.set_yticks(range(len(SMOOTHING_GRID)), [f"{value:g}" for value in SMOOTHING_GRID])
    tuning.set_xlabel("Class 1 prior probability")
    tuning.set_ylabel("Variance smoothing")
    tuning.set_title("Hyperparameter grid for the selected features")
    for y, row in enumerate(values):
        for x, value in enumerate(row):
            tuning.text(x, y, f"{value:.3f}", ha="center", va="center",
                        color="white" if value >= 0.60 else "#142b42", fontsize=9)
    x, y = PRIOR_GRID.index(best_prior), SMOOTHING_GRID.index(best_smoothing)
    tuning.add_patch(Rectangle((x - 0.48, y - 0.48), 0.96, 0.96, fill=False,
                               edgecolor="#ee813d", linewidth=2.5))
    figure.colorbar(heatmap, ax=tuning, label="Validation F1 (class 1)", shrink=0.85)

    sizes = list(range(1, len(history) + 1))
    selection.plot(sizes, [step[2] for step in history], ".-", color="#256198")
    selection.scatter(best_index + 1, best_score, s=65, color="#e07434", zorder=3)
    selection.annotate(f"Selected F1 = {best_score:.3f}", (best_index + 1, best_score),
                       xytext=(0, 10), textcoords="offset points", ha="center")
    selection.set_xticks(sizes)
    selection.set_xlabel("Number of features")
    selection.set_ylabel("Best validation F1 (class 1)")
    selection.set_title("Sequential forward feature selection")
    selection.margins(y=0.2)
    selection.grid(axis="y", alpha=0.25)

    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def plot_gaussian_distributions(features, summaries, output_path, training_name):
    columns = min(2, len(features))
    rows = (len(features) + columns - 1) // columns
    figure, axes = plt.subplots(
        rows, columns, figsize=(5.2 * columns, 3.6 * rows + 0.5),
        layout="constrained", squeeze=False,
    )
    figure.suptitle(f"Fitted Gaussian densities by class\n{training_name}", fontsize=15)
    colors = {0: "#256198", 1: "#b84225"}

    for feature_index, (feature, axis) in enumerate(zip(features, axes.flat)):
        stats = [class_stats[feature_index] for class_stats in summaries.values()]
        left = min(avg - 4 * stdev for avg, stdev in stats)
        right = max(avg + 4 * stdev for avg, stdev in stats)
        x = [left + (right - left) * i / 499 for i in range(500)]

        for label, (avg, stdev) in zip(summaries, stats):
            density = [exp(gaussian_log_density(value, avg, stdev)) for value in x]
            axis.plot(
                x, density, color=colors[label], linewidth=2,
                label=f"Class {label}  (mean {avg:.2f}, SD {stdev:.2f})",
            )
            axis.axvline(avg, color=colors[label], linestyle="--", alpha=0.5)

        axis.set_xlabel("temp_range (max - min)" if feature == "temp_range" else feature)
        axis.set_ylabel("Probability density")
        axis.set_ylim(0, axis.get_ylim()[1] * 1.18)
        axis.grid(axis="y", alpha=0.2)
        axis.legend(loc="upper left", frameon=False, fontsize=9)

    for index in range(len(features), rows * columns):
        axes.flat[index].set_visible(False)

    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def fit_model(instances, labels, features, smoothing, class_priors=None):
    rows = prepare_training_rows(instances, labels, features)
    summaries, counts = summarize_by_class(rows, smoothing)
    return {
        "features": tuple(features),
        "summaries": summaries,
        "class_counts": counts,
        "class_priors": get_class_priors(counts) if class_priors is None else class_priors,
        "smoothing": smoothing,
    }


def tune_model(instances, labels, training_name):
    rows = prepare_training_rows(instances, labels, FEATURE_CANDIDATES)
    folds = make_week_folds(instances, rows, CV_FOLDS)
    logging.info("Forward selection with %d-fold week-grouped CV on %s", CV_FOLDS, training_name)
    history, best_index = select_features(folds, FEATURE_CANDIDATES)
    indices, (prior, smoothing), cv_f1, _ = history[best_index]
    features = [FEATURE_CANDIDATES[i] for i in indices]
    logging.info("Selected validation F1 (class 1): %.4f", cv_f1)
    plot_tuning(history, best_index, TUNING_PLOT_PATH, training_name)
    logging.info("Tuning plot saved to %s", TUNING_PLOT_PATH)
    return fit_model(instances, labels, features, smoothing, {0: 1 - prior, 1: prior})


def training(instances, labels):
    return fit_model(instances, labels, FEATURES, VAR_SMOOTHING)


def predict(instance, parameters):
    features = extract_features(instance, parameters["features"])
    # Add logs of the prior and densities to avoid multiplying tiny numbers.
    scores = {
        label: log(parameters["class_priors"][label]) + gaussian_log_likelihood(features, stats)
        for label, stats in parameters["summaries"].items()
    }
    return max(scores, key=scores.get)


def report(predictions, answers):
    if not answers or len(predictions) != len(answers):
        raise ValueError("Predictions and answers must have the same nonzero length.")
    tn, fp, fn, tp = confusion_counts(answers, predictions)
    accuracy = (tn + tp) / len(answers)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = class_one_f1(tp, fp, fn)
    logging.info("accuracy: %.2f%%", 100 * accuracy)
    logging.info("precision: %.2f%%", 100 * precision)
    logging.info("recall: %.2f%%", 100 * recall)
    logging.info("Class 1 F1: %.2f%%", 100 * f1)
    logging.info("Confusion matrix (rows: actual, columns: predicted): %s", [[tn, fp], [fn, tp]])


def load_raw_data(fname):
    path = Path(fname)
    instances, labels = [], []
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = DictReader(file, restval="", skipinitialspace=True)
        missing = {*RAW_FIELDS, "label"} - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path.name} is missing columns: {', '.join(sorted(missing))}.")
        for row in reader:
            try:
                instance = [convert(row[field].strip()) for field, convert in RAW_FIELDS.items()]
                label = int(row["label"])
            except ValueError as error:
                raise ValueError(f"{path.name}, line {reader.line_num}: {error}") from error
            if label not in (0, 1):
                raise ValueError(f"{path.name}, line {reader.line_num}: expected label 0 or 1.")
            instances.append(instance)
            labels.append(label)
    if not instances:
        raise ValueError(f"{path.name} has no data rows.")
    return instances, labels


def run(train_file, test_file, *, tune=False):
    # Training phase
    training_name = Path(train_file).name
    instances, labels = load_raw_data(train_file)
    logging.debug("Loaded %d training instances from %s", len(instances), train_file)
    if tune:
        parameters = tune_model(instances, labels, training_name)
    else:
        parameters = training(instances, labels)

    rounded_priors = {label: round(value, 4) for label, value in parameters["class_priors"].items()}
    logging.info("Features: %s", ", ".join(parameters["features"]))
    logging.info("Training: %d rows, class counts %s", len(instances), parameters["class_counts"])
    logging.info("Class priors: %s", rounded_priors)
    logging.info("Variance smoothing: %g", parameters["smoothing"])

    # Testing phase
    instances, labels = load_raw_data(test_file)
    logging.info("Testing: %d rows", len(instances))
    predictions = [predict(instance, parameters) for instance in instances]
    report(predictions, labels)

    plot_gaussian_distributions(parameters["features"], parameters["summaries"], PLOT_PATH, training_name)
    logging.info("Plot saved to %s", PLOT_PATH)


def command_line_args():
    parser = ArgumentParser(description="Train and test a Gaussian Naive Bayes classifier.")
    parser.add_argument(
        "-t", "--training", type=Path, default=SCRIPT_DIR / "training.csv",
        help="Path to the training CSV (default: training.csv next to this script).",
    )
    parser.add_argument(
        "-u", "--testing", type=Path, default=SCRIPT_DIR / "testing.csv",
        help="Path to the testing CSV (default: testing.csv next to this script).",
    )
    parser.add_argument(
        "-l", "--log", choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        default="INFO", help="Log level (default: INFO).",
    )
    parser.add_argument(
        "--tune", action="store_true",
        help="Select features and hyperparameters using cross-validation on the training CSV.",
    )
    return parser.parse_args()


def main():
    args = command_line_args()
    logging.basicConfig(level=args.log)
    try:
        run(args.training, args.testing, tune=args.tune)
    except (OSError, ValueError) as error:
        logging.error("%s", error)
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
