"""Запуск веб-интерфейса."""

import argparse

from fashion_gen.app import FashionApp
from fashion_gen.config import AppConfig
from fashion_gen.system import FashionSystem


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true", help="публичная ссылка Gradio")
    args = parser.parse_args()

    system = FashionSystem(AppConfig.load(args.config))
    FashionApp(system).launch(port=args.port, share=args.share)


if __name__ == "__main__":
    main()
