"""Fine-tune a ResEnc L for classification."""

from pipeline.run.midl_finetune import main as fit


def main():
    fit("classification")


if __name__ == "__main__":
    main()
