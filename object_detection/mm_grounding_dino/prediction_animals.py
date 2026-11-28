
import os
import json
from pathlib import Path
from mmdet.apis import DetInferencer

inputfolder = "/media/rdr2/RDR2_dataset_processed_test/PNG/"
outputfolder = "./pred_animals_mmgdino"

config_path = "mmdetection/configs/mm_grounding_dino/grounding_dino_swin-t_pretrain_obj365_rdr2.py"
weights_path = "checkpoints/mm_grounding_dino_tiny_o365_goldg_v3det.pth"

prediction_json = os.path.join(outputfolder, "animals_predictions.json")

os.makedirs(outputfolder, exist_ok=True)

prompt = "animals."
box_threshold = 0.30

image_extensions = (".png", ".jpg", ".jpeg")

image_paths = sorted([
    str(p)
    for p in Path(inputfolder).iterdir()
    if p.suffix.lower() in image_extensions
])

print(f"Found {len(image_paths)} images")

model = DetInferencer(
    model=config_path,
    weights=weights_path,
    device="cuda:0",
    palette="random"
)

all_detections = {}

for i, img_path in enumerate(image_paths, start=1):

    img_name = Path(img_path).stem

    results = model(
        inputs=img_path,
        texts=prompt,
        custom_entities=True,
        pred_score_thr=box_threshold,
        batch_size=1,
        out_dir=outputfolder,
        return_datasamples=True,
        no_save_pred=True
    )

    sample = results["predictions"][0]
    instances = sample.pred_instances

    boxes = instances.bboxes.detach().cpu().tolist()
    scores = instances.scores.detach().cpu().tolist()
    labels = getattr(instances, "label_names", [])

    detections = []

    for j, (box, confidence) in enumerate(zip(boxes, scores)):

        confidence = float(confidence)

        if confidence < box_threshold:
            continue

        class_name = labels[j] if j < len(labels) else prompt.rstrip(".")

        coords = [round(float(x)) for x in box]

        detections.append({
            "class_name": class_name,
            "confidence": round(confidence, 4),
            "box": coords
        })

        print(
            f"[{img_name}] "
            f"[{class_name.upper()}] "
            f"Conf: {confidence:.2f} "
            f"Box: {coords}"
        )

    all_detections[img_name] = detections

    if i % 100 == 0 or i == len(image_paths):
        print(f"Processed {i}/{len(image_paths)} images")

with open(prediction_json, "w") as f:
    json.dump(all_detections, f, indent=4)

print(f"Processed images: {len(all_detections)}")
print(f"Total detections: {sum(len(v) for v in all_detections.values())}")
print(f"Images with detections: {sum(bool(v) for v in all_detections.values())}")
print(f"Images without detections: {sum(not v for v in all_detections.values())}")
print(f"Predictions saved to: {prediction_json}")
