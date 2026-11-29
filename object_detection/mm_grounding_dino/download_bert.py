from transformers import BertConfig, BertModel, AutoTokenizer

save_path = "./checkpoints/bert-base-uncased"

print("Downloading BERT configuration...")
config = BertConfig.from_pretrained("bert-base-uncased")

print("Downloading BERT model...")
model = BertModel.from_pretrained(
    "bert-base-uncased",
    add_pooling_layer=False,
    config=config
)

print("Downloading BERT tokenizer...")
tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")

config.save_pretrained(save_path)
model.save_pretrained(save_path)
tokenizer.save_pretrained(save_path)

print("BERT files saved successfully!")
