import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, f1_score, classification_report
from pathlib import Path
from torch.utils.data import Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
import torch

class ContractDataset(Dataset):
    def __init__(self, df, tokenizer, max_len, label_encoder):
        self.df = df
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.labels = label_encoder.transform(df['label'])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        text = str(self.df.iloc[idx]['text'])
        enc = self.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=self.max_len,
            return_tensors='pt'
        )
        return {
            'input_ids': enc['input_ids'].squeeze(),
            'attention_mask': enc['attention_mask'].squeeze(),
            'labels': torch.tensor(self.labels[idx], dtype=torch.long)
        }

# ---- Load data ----
# Make paths relative to the script's location
SCRIPT_DIR = Path(__file__).parent
DATASET_DIR = SCRIPT_DIR / "dataset"
train_df = pd.read_csv(DATASET_DIR / "train.csv")
val_df = pd.read_csv(DATASET_DIR / "val.csv")

missing_labels = sorted(set(val_df["label"]) - set(train_df["label"]))
if missing_labels:
    print(f"Warning: validation set contains labels not present in training data: {missing_labels}")

combined_labels = pd.concat(
    [train_df["label"], val_df["label"]],
    axis=0,
    ignore_index=True,
)

label_encoder = LabelEncoder()
label_encoder.fit(combined_labels)

tokenizer = AutoTokenizer.from_pretrained("distilbert-base-cased")
num_labels = len(label_encoder.classes_)

train_dataset = ContractDataset(train_df, tokenizer, 512, label_encoder)
val_dataset = ContractDataset(val_df, tokenizer, 512, label_encoder)


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = logits.argmax(axis=-1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "macro_f1": f1_score(labels, preds, average="macro"),
    }

# ---- Model ----
model = AutoModelForSequenceClassification.from_pretrained("distilbert-base-cased", num_labels=num_labels)

base_training_kwargs = dict(
    output_dir="model_out",
    num_train_epochs=10,
    per_device_train_batch_size=2,
    per_device_eval_batch_size=2,
    logging_dir="logs",
    logging_steps=10,
    learning_rate=3e-5,
    weight_decay=0.01,
)

try:
    training_args = TrainingArguments(
        evaluation_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        **base_training_kwargs,
    )
except TypeError:
    print("Note: this transformers version does not support evaluation/save strategies. Falling back to step-based scheduling without automatic best-model loading.")
    training_args = TrainingArguments(
        save_steps=500,
        do_eval=True,
        eval_steps=500,
        **base_training_kwargs,
    )

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    tokenizer=tokenizer,
    compute_metrics=compute_metrics,
)

trainer.train()
metrics = trainer.evaluate()
print("Validation metrics:", metrics)
predictions = trainer.predict(val_dataset)
y_true = predictions.label_ids
y_pred = predictions.predictions.argmax(axis=-1)
print("Validation classification report:")
print(classification_report(y_true, y_pred, target_names=label_encoder.classes_))
trainer.save_model("model_out/final")
print("🎉 Model training complete and saved in model_out/final")
