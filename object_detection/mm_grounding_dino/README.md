# MM-Grounding-DINO

Environment setup and model download instructions for Grounding DINO with MMDetection.

## 1. Create environment

```bash
conda create -n mmgdino python=3.8.20 -y
conda activate mmgdino
```

## 2. Install PyTorch (CUDA 12.1)

```bash
pip install torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cu121
```

Check CUDA:

```bash
python -c "import torch; print(torch.__version__); print(torch.version.cuda); print(torch.cuda.is_available())"
```

## 3. Install OpenMMLab

Install the versions used in the working environment:

```bash
pip install -U openmim==0.3.9
mim install mmengine==0.10.7
mim install mmcv==2.1.0
```

Clone and install MMDetection:

```bash
git clone https://github.com/open-mmlab/mmdetection.git
cd mmdetection
pip install -v -e .
```

## 4. Install additional dependencies

```bash
pip install numpy==1.23.5
pip install opencv-python==5.1.0.95
pip install pycocotools==2.0.7 pycocoevalcap==1.2
pip install scipy==1.10.1 shapely==2.0.7
pip install matplotlib==3.7.5 pandas==2.0.3 pillow==10.4.0
pip install transformers==4.46.3 tokenizers==0.20.3 huggingface-hub==0.36.2
pip install fairscale==0.4.13 nltk==3.9.1 jsonlines==4.0.0
```

Other packages captured in the environment:

```bash
pip install addict==2.4.0 yapf==0.43.0 terminaltables==3.1.10 \
  termcolor==2.4.0 tabulate==0.9.0 tqdm==4.65.2 \
  rich==13.4.2 pyyaml==6.0.3
```

## 5. Model configuration and checkpoint

Project configuration:

```text
mmdetection/configs/grounding_dino/grounding_dino_swin-t_pretrain_obj365_rdr2.py
```

Project checkpoint:

```text
checkpoints/mm_grounding_dino_tiny_o365_goldg_v3det.pth
```

The project uses a custom RDR2 configuration and checkpoint. Keep these files in the paths expected by your prediction scripts.

## 6. Download BERT language model locally

Grounding DINO uses `bert-base-uncased` as its language encoder. Download the pretrained model and tokenizer from Hugging Face and save them locally:

```bash
python - <<'PY'
from transformers import BertModel, AutoTokenizer

model_name = "bert-base-uncased"
save_path = "checkpoints/bert-base-uncased"

model = BertModel.from_pretrained(
    model_name,
    add_pooling_layer=False
)
tokenizer = AutoTokenizer.from_pretrained(model_name)

model.save_pretrained(save_path)
tokenizer.save_pretrained(save_path)

print(f"BERT saved to: {save_path}")
PY
```

The local directory contains the model weights and tokenizer files, for example:

```text
checkpoints/bert-base-uncased/
├── config.json
├── model.safetensors
├── tokenizer_config.json
├── special_tokens_map.json
├── tokenizer.json
└── vocab.txt
```

Update the custom RDR2 config to load BERT from this local directory:

```python
lang_model_name = "checkpoints/bert-base-uncased"
```

Original configuration uses:

```python
lang_model_name = "bert-base-uncased"
```

This is a local copy of the pretrained BERT model; it is not a newly trained or fine-tuned BERT model.

## 8. Coarse, Fine and Animal evaluation

### Coarse evaluation

- Mapping: `gt_Coarse_labelIds_mapping.json`
- Prompt: coarse class names joined as `". ".join(class_names) + "."`
- Box threshold: `0.30`
- Images: `26,310`
- Detections: `37,377`
- Output: `pred_coarse_mmgdino/coarse_predictions.json`

```bash
python -u predictions_coarse.py
```

### Fine evaluation

- Mapping: `gt_Fine_labelIds_mapping.json`
- Prompt: `class_names` excluding background
- `chunked_size = 70`
- `custom_entities = True`
- Box threshold: `0.30`
- Output: `pred_fine_mmgdino/fine_predictions.json`

```bash
nohup python -u predictions_fine.py > predictions_fine.log 2>&1 &
```

### Animal evaluation

- Prompt: `animal`
- Output: `pred_animals_mmgdino/animals_predictions.json`
- Images: `26,310`
- Detections: `30,192`
- Images with detections: `19,202`
- Images without detections: `7,108`

Run the animal prediction script used in the project directory.

### Monitor jobs

```bash
tail -f predictions_fine.log
pgrep -af 'predictions_'
```

## 9. Verify installation and export environment

```bash
python -c "import torch, mmcv, mmengine, mmdet; print('Torch:', torch.__version__); print('CUDA:', torch.version.cuda); print('MMCV:', mmcv.__version__); print('MMEngine:', mmengine.__version__); print('MMDetection:', mmdet.__version__)"
nvidia-smi
```

Export the complete Conda environment:

```bash
conda env export > environment.yml
```

Export pip package versions separately:

```bash
pip freeze > requirements.txt
```

Recreate the environment:

```bash
conda env create -f environment.yml
```

---

**Key versions from the recorded environment**

| Package | Version |
|---|---|
| Python | 3.8.20 |
| PyTorch | 2.1.0+cu121 |
| Torchvision | 0.16.0+cu121 |
| CUDA runtime (PyTorch) | 12.1 |
| MMCV | 2.1.0 |
| MMEngine | 0.10.7 |
| OpenMIM | 0.3.9 |
| NumPy | 1.23.5 |
| OpenCV | 5.1.0.95 |
| Transformers | 4.46.3 |
| pycocotools | 2.0.7 |
