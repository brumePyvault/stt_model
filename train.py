import argparse

from src.trainer import Trainer


def main():

    parser = argparse.ArgumentParser(
        description="Soronexa STT Training Engine"
    )

    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run an isolated training test"
    )

    parser.add_argument(
        "--stop-after",
        type=int,
        default=None,
        help="Pause after a specified global update"
    )

    args = parser.parse_args()

    trainer = Trainer(
        smoke_test=args.smoke
    )

    trainer.train(
        stop_after=args.stop_after
    )


if __name__ == "__main__":

    main()