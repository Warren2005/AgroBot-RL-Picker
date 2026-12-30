"""Fine-tune a COCO-pretrained YOLO on the rendered dataset (PLAN.md, M5).

    python scripts/train_yolo.py --data data/yolo_sim/data.yaml --name m5_yolo11n_s0
    python scripts/train_yolo.py --resume runs/yolo/m5_yolo11n_s0/weights/last.pt
    python scripts/train_yolo.py --weights runs/yolo/m5_yolo11n_s0/weights/best.pt --epochs 10 --name m5_yolo11n_v2

Weights land in runs/yolo/<name>/weights/{best,last}.pt; Ultralytics checkpoints every epoch, so a stopped
run resumes. The pretrained weights (data/weights/yolo11n.pt) are the COCO starting point, mirroring the
paper's transfer learning from COCO.
"""
import argparse
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data/yolo_sim/data.yaml"))
    ap.add_argument("--weights", default=str(ROOT / "data/weights/yolo11n.pt"),
                    help="starting weights: the COCO model, or an earlier run's best.pt to continue fine-tuning")
    ap.add_argument("--name", default="m5_yolo11n_s0")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", default=None, help="path to a last.pt to continue")
    a = ap.parse_args()
    if a.resume:
        YOLO(a.resume).train(resume=True)
        return
    YOLO(a.weights).train(data=a.data, epochs=a.epochs, batch=a.batch, imgsz=a.imgsz, device=a.device,
                          seed=a.seed, deterministic=True, patience=15, workers=4,
                          project=str(ROOT / "runs/yolo"), name=a.name, exist_ok=True, plots=True)


if __name__ == "__main__":
    main()
