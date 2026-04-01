import argparse
import json
from pathlib import Path
import csv

from ultralytics import YOLO


def read_last_results_row(results_csv: Path) -> dict:
    """
    Read the last (final) epoch row from Ultralytics' results.csv.
    Returns {} if the file doesn't exist or can't be parsed.
    """
    if not results_csv.exists():
        return {}
    try:
        with results_csv.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            last = None
            for row in reader:
                last = row
            return last or {}
    except Exception:
        return {}


def main():
    parser = argparse.ArgumentParser(description="Train/val/test YOLOv11 for Pedestrian & Vehicle.")
    parser.add_argument("--data", type=str, default="data.yaml", help="Path to data.yaml")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=50, help="Total epochs to train to")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold for prediction")

    # Run settings
    # In Ultralytics, `project` is typically the base dir like "runs".
    # The task subdir (e.g. "detect") is appended internally.
    parser.add_argument("--project", type=str, default="runs", help="Ultralytics base project directory")
    parser.add_argument("--name", type=str, default="pedveh_yolo11n_run1", help="Ultralytics run name")

    # Resume settings
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume training from runs/detect/<name>/weights/last.pt if available.",
    )
    parser.add_argument(
        "--amp",
        action="store_true",
        help="Enable mixed precision (AMP). If not set, amp=False for more stable CPU/GPU behavior.",
    )
    parser.add_argument(
        "--plots",
        action="store_true",
        help="Enable plots during training. For faster debug runs, keep this off.",
    )

    # Optional: just evaluate / predict without training
    parser.add_argument("--skip_train", action="store_true", help="Skip training and only do val/test/predict.")

    args = parser.parse_args()

    data_yaml = Path(args.data)
    project_dir = Path(args.project)
    # Directories may change if resume isn't possible (we'll fall back to a new run name).
    effective_name = args.name

    # Resolve real run directory (Ultralytics usually uses .../<task>/<name>)
    task_dir = "detect"
    if project_dir.name.lower() == task_dir:
        # User already passed .../detect; don't duplicate.
        base_run_dir = project_dir / args.name
    else:
        base_run_dir = project_dir / task_dir / args.name
    base_weights_dir = base_run_dir / "weights"
    base_best_pt = base_weights_dir / "best.pt"
    base_last_pt = base_weights_dir / "last.pt"
    base_results_csv = base_run_dir / "results.csv"

    already_done_epoch = 0
    if base_results_csv.exists():
        last_row = read_last_results_row(base_results_csv)
        if "epoch" in last_row:
            try:
                already_done_epoch = int(float(last_row["epoch"]))
            except Exception:
                already_done_epoch = 0

    # Choose starting weights
    start_weights = "yolo11n.pt"
    if args.resume and base_last_pt.exists():
        start_weights = str(base_last_pt)

    # Train (with resume fallback)
    if not args.skip_train:
        model = YOLO(start_weights)
        try:
            model.train(
                data=str(data_yaml),
                epochs=args.epochs,
                imgsz=args.imgsz,
                batch=args.batch,
                device=args.device,
                workers=args.workers,
                amp=bool(args.amp),
                plots=bool(args.plots),
                project=str(project_dir),
                name=effective_name,
                resume=bool(args.resume),
            )
        except AssertionError as e:
            # Ultralytics may refuse resume when the checkpoint already finished its original epoch target.
            msg = str(e)
            if args.resume and ("nothing to resume" in msg.lower() or "nothing to resume" in msg):
                additional_epochs = max(int(args.epochs) - int(already_done_epoch), 1)
                effective_name = f"{args.name}_more{additional_epochs}"
                model = YOLO(str(base_last_pt) if base_last_pt.exists() else start_weights)
                model.train(
                    data=str(data_yaml),
                    epochs=additional_epochs,
                    imgsz=args.imgsz,
                    batch=args.batch,
                    device=args.device,
                    workers=args.workers,
                    amp=bool(args.amp),
                    plots=bool(args.plots),
                    project=str(project_dir),
                    name=effective_name,
                    resume=False,
                )
            else:
                raise

    # Resolve best weights (fall back to last.pt if best.pt isn't found)
    if project_dir.name.lower() == task_dir:
        run_dir = project_dir / effective_name
    else:
        run_dir = project_dir / task_dir / effective_name
    weights_dir = run_dir / "weights"
    best_pt = weights_dir / "best.pt"
    last_pt = weights_dir / "last.pt"
    results_csv = run_dir / "results.csv"

    model_pt = str(best_pt if best_pt.exists() else last_pt)
    model = YOLO(model_pt)

    # Val on test split (quantitative)
    test_res = model.val(data=str(data_yaml), split="test", imgsz=args.imgsz, device=args.device, batch=args.batch)
    val_res = model.val(data=str(data_yaml), split="val", imgsz=args.imgsz, device=args.device, batch=args.batch)

    # Predict on test images (qualitative)
    test_images = Path("test/images")
    model.predict(
        source=str(test_images),
        imgsz=args.imgsz,
        conf=args.conf,
        device=args.device,
        save=True,
        project=str(project_dir),
        name=f"{effective_name}_test_pred",
        exist_ok=True,
    )

    # Summarize
    last_row = read_last_results_row(results_csv)
    summary = {
        "data_yaml": str(data_yaml),
        "run_dir": str(run_dir),
        "model_used": model_pt,
        "test": {
            "mAP50": float(test_res.box.map50) if hasattr(test_res, "box") else None,
            "mAP50_95": float(test_res.box.map) if hasattr(test_res, "box") else None,
        },
        "val": {
            "mAP50": float(val_res.box.map50) if hasattr(val_res, "box") else None,
            "mAP50_95": float(val_res.box.map) if hasattr(val_res, "box") else None,
        },
        "last_results_csv_row": last_row,
        "files": {
            "best_pt": str(best_pt) if best_pt.exists() else None,
            "last_pt": str(last_pt) if last_pt.exists() else None,
            "results_csv": str(results_csv) if results_csv.exists() else None,
        },
    }

    summary_path = run_dir / "experiment_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== Experiment Summary ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"\nWrote: {summary_path}")


if __name__ == "__main__":
    main()

