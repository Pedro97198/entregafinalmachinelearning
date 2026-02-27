#!/usr/bin/env python3
"""Genera predicciones para el reto de bicicletas (horizonte de 3 horas)."""

from __future__ import annotations

import csv
import math
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parent
TRAIN_FILE = ROOT / "trainingStations.csv"
DEPLOY_FILE = ROOT / "deployStations.csv"
TEST_FILE = ROOT / "testStations.csv"
DIST_FILE = ROOT / "Stations_DistanceMatrix.csv"
SAMPLE_FILE = ROOT / "sample_submission_with_zeros.csv"
OUTPUT_FILE = ROOT / "submission.csv"

FEATURE_COLUMNS = [
    "bikes_3h_ago",
    "full_profile_bikes",
    "short_profile_bikes",
    "full_profile_3h_diff_bikes",
    "short_profile_3h_diff_bikes",
    "temperature.C",
    "relHumidity.HR",
    "windMeanSpeed.m.s",
    "precipitation.l.m2",
    "isHoliday",
    "numDocks",
]


Row = Dict[str, str]


def load_csv(path: Path) -> List[Row]:
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def to_float(value: str) -> Optional[float]:
    if value is None:
        return None
    text = value.strip()
    if text == "":
        return None
    return float(text)


def compute_feature_means(rows: Iterable[Row], columns: Sequence[str]) -> Dict[str, float]:
    totals = defaultdict(float)
    counts = defaultdict(int)
    for row in rows:
        for col in columns:
            val = to_float(row[col])
            if val is not None:
                totals[col] += val
                counts[col] += 1
    return {col: (totals[col] / counts[col] if counts[col] else 0.0) for col in columns}


def build_feature_vector(row: Row, means: Dict[str, float], distance_prior: float) -> List[float]:
    hour = int(float(row["hour"]))
    angle = 2.0 * math.pi * hour / 24.0
    features = [1.0]
    for col in FEATURE_COLUMNS:
        val = to_float(row[col])
        features.append(val if val is not None else means[col])
    features.append(math.sin(angle))
    features.append(math.cos(angle))
    features.append(distance_prior)
    return features


def solve_linear_system(matrix: List[List[float]], target: List[float]) -> List[float]:
    n = len(target)
    aug = [row[:] + [target[i]] for i, row in enumerate(matrix)]

    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot][col]) < 1e-12:
            continue
        aug[col], aug[pivot] = aug[pivot], aug[col]

        pivot_val = aug[col][col]
        for j in range(col, n + 1):
            aug[col][j] /= pivot_val

        for r in range(n):
            if r == col:
                continue
            factor = aug[r][col]
            if factor == 0:
                continue
            for j in range(col, n + 1):
                aug[r][j] -= factor * aug[col][j]

    return [aug[i][n] for i in range(n)]


def fit_ridge_regression(
    rows: Iterable[Row],
    means: Dict[str, float],
    distance_lookup: Dict[Tuple[str, int], float],
    alpha: float = 0.2,
) -> List[float]:
    dim = 1 + len(FEATURE_COLUMNS) + 3
    xtx = [[0.0] * dim for _ in range(dim)]
    xty = [0.0] * dim

    for row in rows:
        key = (row["station"], int(float(row["weekhour"])))
        prior = distance_lookup.get(key, 0.0)
        x = build_feature_vector(row, means, prior)
        y = float(row["bikes"])

        for i in range(dim):
            xty[i] += x[i] * y
            xi = x[i]
            for j in range(dim):
                xtx[i][j] += xi * x[j]

    for i in range(1, dim):
        xtx[i][i] += alpha

    return solve_linear_system(xtx, xty)


def predict_row(
    row: Row,
    coeffs: Sequence[float],
    means: Dict[str, float],
    station_bias: Dict[str, float],
    weekhour_bias: Dict[Tuple[str, int], float],
    distance_lookup: Dict[Tuple[str, int], float],
) -> float:
    weekhour = int(float(row["weekhour"]))
    key = (row["station"], weekhour)
    prior = distance_lookup.get(key, 0.0)
    x = build_feature_vector(row, means, prior)
    pred = sum(c * v for c, v in zip(coeffs, x))
    pred += station_bias.get(row["station"], 0.0)
    pred += 0.6 * weekhour_bias.get(key, 0.0)
    if prior > 0:
        pred = 0.8 * pred + 0.2 * prior

    num_docks = to_float(row["numDocks"]) or 0.0
    return max(0.0, min(num_docks, pred))


def build_distance_lookup(training_rows: Sequence[Row], target_rows: Sequence[Row]) -> Dict[Tuple[str, int], float]:
    # Ratio medio bikes/numDocks por estación y weekhour de estaciones históricas.
    ratio_by_station_weekhour: Dict[Tuple[str, int], List[float]] = defaultdict(list)
    for row in training_rows:
        num_docks = to_float(row["numDocks"]) or 0.0
        if num_docks <= 0:
            continue
        key = (row["station"], int(float(row["weekhour"])))
        ratio_by_station_weekhour[key].append(float(row["bikes"]) / num_docks)

    ratio_mean = {k: sum(v) / len(v) for k, v in ratio_by_station_weekhour.items()}

    with DIST_FILE.open(newline="", encoding="utf-8") as fh:
        distance_rows = list(csv.DictReader(fh))

    distance_map: Dict[str, Dict[str, float]] = {}
    for row in distance_rows:
        station = row["station"]
        entries: Dict[str, float] = {}
        for key, value in row.items():
            if key == "station":
                continue
            if not key.startswith("X"):
                continue
            entries[key[1:]] = float(value)
        distance_map[station] = entries

    training_stations = {row["station"] for row in training_rows}
    lookup: Dict[Tuple[str, int], float] = {}
    for row in target_rows:
        station = row["station"]
        weekhour = int(float(row["weekhour"]))
        num_docks = to_float(row["numDocks"]) or 0.0
        if num_docks <= 0:
            continue

        weighted_sum = 0.0
        total_weight = 0.0
        for train_station in training_stations:
            ratio = ratio_mean.get((train_station, weekhour))
            if ratio is None:
                continue
            distance = distance_map.get(station, {}).get(train_station)
            if distance is None:
                continue
            weight = 1.0 / (distance + 0.1)
            weighted_sum += weight * ratio
            total_weight += weight

        if total_weight > 0:
            lookup[(station, weekhour)] = (weighted_sum / total_weight) * num_docks

    return lookup


def calculate_biases(
    rows: Sequence[Row],
    coeffs: Sequence[float],
    means: Dict[str, float],
    distance_lookup: Dict[Tuple[str, int], float],
) -> Tuple[Dict[str, float], Dict[Tuple[str, int], float]]:
    station_residuals: Dict[str, List[float]] = defaultdict(list)
    weekhour_residuals: Dict[Tuple[str, int], List[float]] = defaultdict(list)

    for row in rows:
        weekhour = int(float(row["weekhour"]))
        key = (row["station"], weekhour)
        prior = distance_lookup.get(key, 0.0)
        x = build_feature_vector(row, means, prior)
        pred = sum(c * v for c, v in zip(coeffs, x))
        actual = float(row["bikes"])
        residual = actual - pred
        station_residuals[row["station"]].append(residual)
        weekhour_residuals[key].append(residual)

    station_bias = {k: sum(v) / len(v) for k, v in station_residuals.items()}
    weekhour_bias = {k: sum(v) / len(v) for k, v in weekhour_residuals.items() if len(v) >= 3}
    return station_bias, weekhour_bias


def mae(rows: Sequence[Row], preds: Sequence[float]) -> float:
    err = 0.0
    for row, pred in zip(rows, preds):
        err += abs(float(row["bikes"]) - pred)
    return err / len(rows)


def load_sample_ids(path: Path) -> List[str]:
    with path.open(newline="", encoding="utf-8") as fh:
        return [row["Id"] for row in csv.DictReader(fh)]


def write_submission(ids: Sequence[str], predictions: Dict[str, float], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["Id", "bikes"])
        for sample_id in ids:
            writer.writerow([sample_id, round(predictions[sample_id], 6)])


def main() -> None:
    training_rows = load_csv(TRAIN_FILE)
    deploy_rows = load_csv(DEPLOY_FILE)
    test_rows = load_csv(TEST_FILE)

    means = compute_feature_means(training_rows + deploy_rows, FEATURE_COLUMNS)

    # Validación rápida: entrenar con training y evaluar en deploy.
    distance_for_train = build_distance_lookup(training_rows, training_rows + deploy_rows + test_rows)
    coeffs_train = fit_ridge_regression(training_rows, means, distance_for_train)
    station_bias_train, weekhour_bias_train = calculate_biases(
        training_rows, coeffs_train, means, distance_for_train
    )
    deploy_preds = [
        predict_row(
            row,
            coeffs_train,
            means,
            station_bias_train,
            weekhour_bias_train,
            distance_for_train,
        )
        for row in deploy_rows
    ]
    print(f"MAE en deploy (entrenando solo con training): {mae(deploy_rows, deploy_preds):.4f}")

    # Entrenamiento final con todos los datos etiquetados.
    full_rows = training_rows + deploy_rows
    distance_for_full = build_distance_lookup(full_rows, full_rows + test_rows)
    coeffs_full = fit_ridge_regression(full_rows, means, distance_for_full)
    station_bias, weekhour_bias = calculate_biases(full_rows, coeffs_full, means, distance_for_full)

    predictions_by_id: Dict[str, float] = {}
    for row in test_rows:
        pred = predict_row(
            row,
            coeffs_full,
            means,
            station_bias,
            weekhour_bias,
            distance_for_full,
        )
        predictions_by_id[row["Id"]] = pred

    sample_ids = load_sample_ids(SAMPLE_FILE)
    missing_ids = [sample_id for sample_id in sample_ids if sample_id not in predictions_by_id]
    if missing_ids:
        raise ValueError(f"Faltan IDs de predicción: {missing_ids[:5]}")

    write_submission(sample_ids, predictions_by_id, OUTPUT_FILE)
    print(f"Fichero generado: {OUTPUT_FILE.name} ({len(sample_ids)} filas)")


if __name__ == "__main__":
    main()
