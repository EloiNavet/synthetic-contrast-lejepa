"""Fine-tune a ResEnc L for segmentation."""

from pipeline.run.midl_finetune import main as fit


def main():
    fit("segmentation")


if __name__ == "__main__":
    main()
