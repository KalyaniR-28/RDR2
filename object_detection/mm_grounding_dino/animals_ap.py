import json
import torch
from torchmetrics.detection.mean_ap import MeanAveragePrecision

with open("/media/rdr2/RDR2_dataset_processed_test/all_captures.json", "r") as f:
    gt_data = json.load(f)

with open("./pred_animals_mmgdino/animals_predictions.json", "r") as f:
    pred_data = json.load(f)

metric = MeanAveragePrecision(box_format="xyxy", iou_type="bbox", class_metrics=True)
eval_class_id = 0

def extract_capture_id(pred_key):
    parts = pred_key.split("_")
    return parts[1] if len(parts) > 1 else pred_key

for pred_key, pred_items in pred_data.items():
    capture_id = extract_capture_id(pred_key)

    if capture_id not in gt_data:
        continue

    gt_entities = gt_data[capture_id].get("Entities", [])

    gt_boxes = [
        ent["BoundingBoxCalculated"]
        for ent in gt_entities
        if ent.get("BoundingBoxCalculated")
    ]

    target = [{
        "boxes": torch.tensor(gt_boxes, dtype=torch.float32).reshape(-1, 4),
        "labels": torch.full((len(gt_boxes),), eval_class_id, dtype=torch.int64)
    }]

    p_boxes = [item["box"] for item in pred_items if item.get("box")]
    p_scores = [item.get("confidence", 0.0) for item in pred_items if item.get("box")]

    preds = [{
        "boxes": torch.tensor(p_boxes, dtype=torch.float32).reshape(-1, 4),
        "scores": torch.tensor(p_scores, dtype=torch.float32),
        "labels": torch.full((len(p_boxes),), eval_class_id, dtype=torch.int64)
    }]

    metric.update(preds, target)

results = metric.compute()

print("\nAP")
print(f"mAP [IoU=0.50:0.95]: {results['map'].item():.4f}")
print(f"mAP [IoU=0.50]:      {results['map_50'].item():.4f}")
print(f"mAP [IoU=0.75]:      {results['map_75'].item():.4f}")
print(f"mAP (Small objects):  {results['map_small'].item():.4f}")
print(f"mAP (Medium objects): {results['map_medium'].item():.4f}")
print(f"mAP (Large objects):  {results['map_large'].item():.4f}")
print(f"Recall 100:           {results['mar_100'].item():.4f}")