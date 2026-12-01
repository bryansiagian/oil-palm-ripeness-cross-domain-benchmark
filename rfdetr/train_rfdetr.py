from pathlib import Path
from rfdetr import RFDETRBase

ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = ROOT / "data" / "processed" / "dataset1"
OUTPUT_DIR = ROOT / "results" / "rfdetr" / "dataset1"

def main():
    model = RFDETRBase()

    model.train(
        dataset_dir=str(DATASET_DIR),
        output_dir=str(OUTPUT_DIR),
        epochs=100,
        batch_size=2,
        grad_accum_steps=2,
        lr=1e-4,
        num_workers=2,
        accelerator="gpu",
        devices=1,
        class_names=["Unripe", "Ripe"],
        run_test=True,
        seed=42,
    )

if __name__ == "__main__":
    main()
