"""Synthetic data, random streams and parallel execution shared by the figure scripts."""
import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
              "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")  # one thread per process; see run_conditions

import argparse
import csv
import hashlib
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import cached_property, partial
from pathlib import Path

import numpy as np
from scipy.signal import lfilter

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # makes fluctuation_test importable

T = 256
BATCH = 50  # replications per batch; bootstrap streams are defined per batch
NOISE_LABELS = {"white": "white", "ar1": "AR(1)", "pink": "$1/f$", "brown": "$1/f^2$"}


@dataclass(frozen=True)
class Condition:
    """One simulated setting. Population 2 is absent when snr2_db is None."""

    N: int
    noise: str                    # "white", "ar1", "pink" (1/f) or "brown" (1/f^2)
    fluctuation: str              # "amp" (random gain), "rank1", "rank2" or "rank3"
    snr1_db: float
    snr2_db: float | None = None
    nu1: float = 0.1
    nu2: float = 0.1
    m: int = 64                   # support length

    @property
    def support(self):
        start = (T - self.m) // 2
        return start, start + self.m

    @property
    def key(self):
        """Text that identifies the setting and seeds its random streams."""
        text = (f"m{self.m}|N{self.N}|noise={self.noise}|var={self.fluctuation}"
                f"|snrA={self.snr1_db:g}|nuA={self.nu1:g}")
        if self.snr2_db is not None:
            text += f"|snrB={self.snr2_db:g}|nuB={self.nu2:g}"
        return text

    @cached_property
    def populations(self):
        first = Population(self.m, self.noise, self.fluctuation, self.snr1_db, self.nu1)
        if self.snr2_db is None:
            return (first,)
        return first, Population(self.m, self.noise, self.fluctuation, self.snr2_db, self.nu2)

    def sample(self, population, replications, stream):
        """Data of shape (len(replications), N, T); each replication has its own seed."""
        source = self.populations[population]
        return np.stack([source.sample(self.N, stream.generator(population, r))
                         for r in replications])


class Stream:
    """Independent random generators derived from a master seed and a text label."""

    def __init__(self, master_seed, label):
        digest = hashlib.sha256(label.encode()).digest()
        self.master_seed = master_seed
        self.words = tuple(int.from_bytes(digest[i:i + 4], "little") for i in range(0, 16, 4))

    def generator(self, *index):
        return np.random.default_rng(
            np.random.SeedSequence(self.master_seed, spawn_key=self.words + index))


class Population:
    """Gaussian realizations x = s + v + n with fluctuation index nu and given SNR."""

    def __init__(self, m, noise, fluctuation, snr_db, nu):
        self.start = (T - m) // 2
        self.m = m
        self.noise = noise
        self.mean = _bumps(m, ((0.20, 0.05), (0.40, 0.07), (0.65, 0.10))) @ (0.5, -1.0, 0.8)
        self.mean *= np.sqrt(m / (self.mean @ self.mean))  # energy p = m
        p = self.mean @ self.mean
        if fluctuation == "amp":
            self.modes = self.mean[:, None]
            self.mode_variance = nu
        else:  # smooth shape changes; mode variance chosen so that q / p^2 = nu
            rank = int(fluctuation.removeprefix("rank"))
            modes = _bumps(m, ((0.40, 0.12), (0.65, 0.12), (0.20, 0.06))[:rank])
            self.modes = modes / np.linalg.norm(modes, axis=0)
            self.mode_variance = nu * p**2 / np.sum((self.modes.T @ self.mean)**2)
        self.nu = nu
        self.V = self.mode_variance * np.sum(self.modes**2) / p  # trace index tr(C_v) / p
        self.noise_variance = p / (m * 10**(snr_db / 10))        # SNR = p / (m c(0))

    def sample(self, N, rng):
        innovations = rng.standard_normal((N, 4 * T if self.noise in ("pink", "brown") else T))
        scores = rng.standard_normal((N, self.modes.shape[1]))
        X = np.sqrt(self.noise_variance) * _color(innovations, self.noise)
        X[:, self.start:self.start + self.m] += (
            self.mean + np.sqrt(self.mode_variance) * scores @ self.modes.T)
        return X


def _bumps(m, components):
    """Gaussian bumps in columns; centres and widths are fractions of m."""
    t = np.arange(m)[:, None]
    centre, width = m * np.array(components).T
    return np.exp(-0.5 * ((t - centre) / width)**2)


def _color(innovations, noise):
    """Unit-variance stationary noise from white innovations."""
    if noise == "white":
        return innovations
    if noise == "ar1":
        rho = 0.9
        innovations[:, 1:] *= np.sqrt(1 - rho**2)
        return lfilter([1.0], [1.0, -rho], innovations, axis=-1)
    L = innovations.shape[-1]  # power law: circulant filter of length 4T, first T samples
    frequency = np.abs(np.fft.fftfreq(L))
    frequency[0] = 1 / L
    spectrum = frequency ** -{"pink": 1.0, "brown": 2.0}[noise]
    spectrum /= spectrum.mean()
    amplitude = np.sqrt(spectrum[:L // 2 + 1])
    return np.fft.irfft(amplitude * np.fft.rfft(innovations, axis=-1), n=L, axis=-1)[:, :T]


# ------------------------------------------------------------ command line and files
def parse_arguments(description, default_replications):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--simulate", action="store_true",
                        help="rerun the Monte Carlo experiment (many CPU hours)")
    parser.add_argument("--replications", type=int, default=default_replications,
                        help="with --simulate: replications per condition "
                             "(default: %(default)s, as in the letter)")
    parser.add_argument("--workers", type=int, default=1,
                        help="with --simulate: number of parallel processes")
    arguments = parser.parse_args()
    if arguments.replications < 2 or arguments.workers < 1:
        parser.error("--replications must be at least 2 and --workers at least 1")
    return arguments


def run_conditions(function, conditions, replications, workers):
    """Evaluate function(condition, replications) -> list of rows for every condition."""
    began, rows = time.time(), []
    with ProcessPoolExecutor(workers) as pool:
        results = pool.map(partial(function, replications=replications), conditions)
        for count, result in enumerate(results, 1):
            rows += result
            print(f"{count}/{len(conditions)} conditions, {time.time() - began:.0f} s",
                  flush=True)
    return rows


def write_rows(path, rows):
    path.parent.mkdir(exist_ok=True)
    with open(path, "w", newline="") as file:
        writer = csv.DictWriter(file, rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print("saved", path.relative_to(ROOT))


def read_rows(path):
    """CSV rows as dictionaries, with numbers converted to float."""
    def convert(text):
        try:
            return float(text)
        except ValueError:
            return text
    with open(path, newline="") as file:
        return [{k: convert(v) for k, v in row.items()} for row in csv.DictReader(file)]
