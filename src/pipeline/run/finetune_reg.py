"""Fine-tune a ResEnc L for regression."""

from pipeline.run.midl_finetune import main as fit


def main():
    fit("regression")


if __name__ == "__main__":
    main()
