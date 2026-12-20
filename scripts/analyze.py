"""Считает метрики E1–E6 и сохраняет таблицы и графики в results/report."""

import argparse

import torch

from fashion_gen.config import AppConfig
from fashion_gen.experiments.analysis import ReportBuilder
from fashion_gen.models import FashionClipEncoder


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()

    config = AppConfig.load(args.config)
    # Для анализа нужен только FashionCLIP: генератор и VLM не загружаются
    device = "cuda" if torch.cuda.is_available() else "cpu"
    encoder = FashionClipEncoder(config.scoring.fashion_clip_model, device)
    ReportBuilder(config, encoder).build()


if __name__ == "__main__":
    main()
