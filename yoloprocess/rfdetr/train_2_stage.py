from transformers import AutoModelForImageClassification
import torch
YOUR_NUM_CLASSES = 3

DATASET_PATH = ""
OUTPUT_PATH = ""

# Load the pre-trained DINOv2 model
pd_model = AutoModelForImageClassification.from_pretrained("facebook/dinov2-base", num_labels=YOUR_NUM_CLASSES)
pd_model.classifier = torch.nn.Linear(pd_model.config.hidden_size, YOUR_NUM_CLASSES)

from datasets import load_dataset

# Load your custom dataset
dataset = load_dataset(DATASET_PATH)

from transformers import Trainer, TrainingArguments

training_args = TrainingArguments(
    output_dir="./results",
    evaluation_strategy="epoch",
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    num_train_epochs=100,
    save_steps=500,
    save_total_limit=2,
    load_best_model_at_end=True
)

trainer = Trainer(
    model=pd_model,
    args=training_args,
    train_dataset=dataset["train"],
    eval_dataset=dataset["val"],
)

trainer.train()

trainer.save_model("./final_model")

from transformers import AutoModel

dino_model = AutoModel.from_pretrained("./final_model")

from rfdetr import RFDETRBase

DATASET_PATH = ""
OUTPUT_PATH = ""

model_rf = RFDETRBase()

model_rf.train(
    dataset_dir=DATASET_PATH,
    epochs=10,
    batch_size=4,
    grad_accum_steps=4,
    lr=5e-5,
    output_dir=OUTPUT_PATH,
    plots=True
)

model_rf.val(
    dataset_dir=DATASET_PATH,
    plots=True
)