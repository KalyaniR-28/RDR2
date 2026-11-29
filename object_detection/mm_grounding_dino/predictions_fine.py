
import os
import re
import json
from pathlib import Path
from mmdet.apis import DetInferencer

inputfolder = "/media/rdr2/RDR2_dataset_processed_test/PNG/"
mapping_path = "/media/rdr2/RDR2_dataset_processed_test/gt_Fine_labelIds_mapping.json"
outputfolder = "./pred_fine_mmgdino"

config_path = "mmdetection/configs/mm_grounding_dino/grounding_dino_swin-t_pretrain_obj365_rdr2.py"
weights_path = "checkpoints/mm_grounding_dino_tiny_o365_goldg_v3det.pth"

os.makedirs(outputfolder, exist_ok=True)

with open(mapping_path) as f:
    finefile = json.load(f)

class_names = [k for k in finefile if k.lower() != "background"]
prompt = [tuple(class_names)]

class_lookup = {
    re.sub(r'\s+', ' ', re.sub(r'_', ' ', re.sub(r'\(.*\)', '', name))).strip(): name
    for name in class_names
}

box_threshold = 0.30

image_paths = sorted(
    str(p) for p in Path(inputfolder).iterdir()
    if p.suffix.lower() in (".png", ".jpg", ".jpeg")
)

model = DetInferencer(
    model=config_path,
    weights=weights_path,
    device="cuda:0",
    palette="random"
)

model.model.test_cfg.chunked_size = 60

all_detections = {}

for img_path in image_paths:

    img_name = Path(img_path).stem

    results = model(
        inputs=img_path,
        texts=prompt,
        custom_entities=True,
        pred_score_thr=box_threshold,
        out_dir=outputfolder,
        return_datasamples=True,
        no_save_pred=True
    )

    instances = results["predictions"][0].pred_instances
    boxes = instances.bboxes.cpu().tolist()
    scores = instances.scores.cpu().tolist()
    labels = getattr(instances, "label_names", None)

    if labels is None:
        labels = [class_names[int(i)] for i in instances.labels.cpu().tolist()]

    detections = []

    for box, score, label in zip(boxes, scores, labels):

        classificationname = class_lookup.get(str(label).strip())
        score = float(score)

        if score < box_threshold or classificationname is None:
            continue

        detections.append({
            "class_name": classificationname,
            "id": finefile[classificationname],
            "confidence": round(score, 4),
            "box": [round(float(x)) for x in box]
        })

    all_detections[img_name] = detections

output_json = os.path.join(outputfolder, "fine_predictions.json")

with open(output_json, "w") as f:
    json.dump(all_detections, f, indent=4)

print(f"Processed images: {len(all_detections)}")
print(f"Total detections: {sum(len(v) for v in all_detections.values())}")
print(f"Predictions saved to: {output_json}")
