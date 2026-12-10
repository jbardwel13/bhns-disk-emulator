"""Predict BH–NS disk ejecta for one system or a CSV of systems."""

import argparse
import csv
import json
import math
import os
import tempfile
from pathlib import Path

import numpy as np


BASE = ("bh_mass_Msun", "disk_mass_Msun", "alpha")
INPUTS = {"lhd30": BASE, "lhd100": BASE + ("radius_km", "entropy", "Ye", "spin")}
TARGETS = ("fdisk", "vinf", "X_La", "mwv", "final_Ye")


def radius(m):
    """(Eq. 1)."""
    if m.real <= 5:
        return 50.0
    if m.real <= 8:
        return 50 + (m - 5) * 10 / 3
    if m.real <= 10:
        return 60 + (m - 8) * 15
    return 90 + (m - 10) * 6


def model_features(x):
    """Build the network input vector, using disk compactness as its fourth feature."""
    r = radius(x[0]) if len(x) == 3 else x[3]
    #C_d = (M_BH / 5 solar masses) * (50 km / R_d)
    compactness = 10 * x[0] / r
    return np.concatenate((x[:3], [compactness], x[4:]))


def member_values(weights, spec, features):
    """Return one prediction per ensemble member for a single target; lanthanides are in log10 space."""
    inputs = np.broadcast_to(features, (len(weights["w0"]), len(features)))

    def linear(i, x):
        return np.einsum("mij,mj->mi", weights[f"w{i}"], x) + weights[f"b{i}"]

    def act(x):
        if spec["activation"] == "tanh":
            return np.tanh(x)
        positive = x.real >= 0
        e = np.exp(np.where(positive, -x, x))
        return x * np.where(positive, 1, e) / (1 + e)

    style = spec["style"]
    if style == "residual":
        h = linear(0, inputs)
        h = act(h + linear(2, act(linear(1, h))))
        result = linear(3, h)
    elif style == "linear_skip":
        result = linear(1, act(linear(0, inputs))) + linear(2, inputs)
    else:
        h = inputs
        for i in range(spec["layers"] - 1):
            h = act(linear(i, h))
        result = linear(spec["layers"] - 1, h)

    value = result[:, 0]
    if spec["metric"] == "velocity_from_log10":
        return 10 ** np.where(value.real < -15, -15, np.where(value.real > 6, 6, value))
    return value


class Emulator:
    """Load a dataset's weights once and reuse them across predictions."""

    def __init__(self, dataset="lhd100"):
        if dataset not in INPUTS:
            raise ValueError(f"Choose one of {tuple(INPUTS)}")

        folder = Path(__file__).resolve().parent / "models" / dataset
        self.spec = json.loads((folder / "domain.json").read_text())
        self.dataset = dataset
        self.inputs = INPUTS[dataset]
        self.weights = {}

        for target in TARGETS:
            with np.load(folder / (target + ".npz"), allow_pickle=False) as bundle:
                self.weights[target] = {
                    k: np.asarray(bundle[k], dtype=np.float64) for k in bundle.files
                }

    def predict(self, *, output_level=0, **parameters):
        """Evaluate one point in physical coordinates. Level 1 adds dispersion and flag details; 
        level 2 also adds input derivatives. Jacobian rows use output units per input unit."""
        if output_level not in (0, 1, 2):
            raise ValueError("output_level must be 0, 1 or 2")
        if set(parameters) != set(self.inputs):
            raise ValueError(f"Expected exactly {self.inputs}, got {tuple(parameters)}")

        values = [float(parameters[k]) for k in self.inputs]
        if not all(math.isfinite(x) for x in values):
            raise ValueError("Every input must be finite")
        if min(values[:2]) <= 0 or (self.dataset == "lhd100" and values[3] <= 0):
            raise ValueError("Masses and supplied radius must be positive")

        x = np.asarray(values)
        features = model_features(x)
        bounds = self.spec["bounds"]
        flags = {
            k: not lo - 1e-12 <= v <= hi + 1e-12
            for (k, (lo, hi)), v in zip(bounds.items(), features.tolist())
        }
        near = {
            k: not flags[k] and min(v - lo, hi - v) <= 0.05 * (hi - lo) + 1e-12
            for (k, (lo, hi)), v in zip(bounds.items(), features.tolist())
        }

        if output_level == 2:
            step = 1e-20
            coordinates = []
            #Perturb one physical input at a time: Im(f(x + ih)) / h gives its derivative.
            for i in range(len(x)):
                probe = x.astype(complex)
                probe[i] += 1j * step
                coordinates.append(model_features(probe))

        preds, sigma, high, jac = {}, {}, {}, {}
        for target in TARGETS:
            name = "log10_X_La" if target == "X_La" else target
            weights, spec = self.weights[target], self.spec["targets"][target]
            members = member_values(weights, spec, features)
            preds[name] = float(members.mean())
            sigma[name] = float(members.std())
            high[name] = sigma[name] > spec["spread_p95"]

            if output_level == 2:
                jac[name] = {
                    k: float(member_values(weights, spec, probe).mean().imag / step)
                    for k, probe in zip(self.inputs, coordinates)
                }

        result = {
            "predictions": preds,
            "extrapolated": any(flags.values()),
            "near_boundary": any(near.values()),
            "high_dispersion": any(high.values()),
        }
        if output_level:
            result.update(
                ensemble_std=sigma,
                outside_training_range=flags,
                near_boundary_by_feature=near,
                high_dispersion_by_target=high,
            )
        if output_level == 2:
            result["jacobian"] = jac
        return result


def flatten_result(result, prefix=""):
    """Flatten nested results into CSV columns such as jacobian.fdisk.alpha."""
    for key, value in result.items():
        name = prefix + key
        if isinstance(value, dict):
            yield from flatten_result(value, name + ".")
        else:
            yield name, value


def predict_csv(model, source, destination, output_level=0):
    """Append predictions to each input row while preserving the original CSV columns."""
    source, destination = Path(source), Path(destination)
    if source.resolve() == destination.resolve():
        raise ValueError("Choose a separate output file")

    with source.open(encoding="utf-8-sig", newline="") as incoming:
        reader = csv.DictReader(incoming)
        headers = reader.fieldnames or []
        if len(headers) != len(set(headers)) or not set(model.inputs).issubset(headers):
            raise ValueError(f"Use unique column names and include {model.inputs}")

        with tempfile.NamedTemporaryFile(
            mode="w",
            dir=destination.parent,
            newline="",
            encoding="utf-8",
            delete=False,
        ) as outgoing:
            temp = Path(outgoing.name)
            try:
                writer = None
                for row in reader:
                    if None in row or None in row.values():
                        raise ValueError(f"Wrong column count at line {reader.line_num}")

                    try:
                        result = model.predict(
                            **{k: row[k] for k in model.inputs},
                            output_level=output_level,
                        )
                    except ValueError as exc:
                        raise ValueError(f"Line {reader.line_num}: {exc}") from exc

                    flat = dict(flatten_result(result))
                    if writer is None:
                        if set(flat).intersection(headers):
                            raise ValueError("An input column already uses a result column name")
                        writer = csv.DictWriter(outgoing, fieldnames=headers + list(flat))
                        writer.writeheader()
                    writer.writerow({**row, **flat})

                if writer is None:
                    raise ValueError("Input CSV contains no data rows")
                outgoing.close()
                os.replace(temp, destination)
            finally:
                temp.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=INPUTS)
    parser.add_argument("--output-level", type=int, choices=[0, 1, 2], default=0)
    parser.add_argument("--input-csv", type=Path)
    parser.add_argument("--output-csv", type=Path)
    for name in INPUTS["lhd100"]:
        parser.add_argument("--" + name, type=float)

    args = vars(parser.parse_args())
    emulator = Emulator(args.pop("dataset"))
    source, dest = args.pop("input_csv"), args.pop("output_csv")
    level = args.pop("output_level")
    point = {k: v for k, v in args.items() if v is not None}

    try:
        if source:
            if point:
                parser.error("Choose direct parameters or --input-csv")
            dest = dest or source.with_name(source.stem + "_predictions.csv")
            predict_csv(emulator, source, dest, level)
            print(dest)
        else:
            if dest:
                parser.error("--output-csv requires --input-csv")
            print(json.dumps(emulator.predict(**point, output_level=level), indent=2))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))