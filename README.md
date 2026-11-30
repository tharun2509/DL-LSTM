# DL- Developing a Deep Learning Model for NER using LSTM

## AIM
To develop an LSTM-based model for recognizing the named entities in the text.

## Problem Statement and Dataset
Named Entity Recognition (NER) is a sequence-tagging NLP task that identifies and classifies key entities in unstructured text—such as person names, organizations, locations, and dates—into predefined entity tags. In this experiment, a Bidirectional Long Short-Term Memory (BiLSTM) network is developed to capture both past and future word context in a sentence and predict the corresponding entity tag for each token.

The model is trained on the annotated **NER Dataset (`ner_dataset.csv`)**, which contains sentence numbers, tokenized words, and BIO-style entity tags (such as `O`, `B-per`, `I-per`, `B-org`, `B-geo`, `B-tim`, etc.).

## DESIGN STEPS
### STEP 1:
Load the NER dataset (`ner_dataset.csv`), forward-fill missing sentence numbers, extract unique words and tags, add the `"ENDPAD"` token, and create `word2idx`, `tag2idx`, and `idx2tag` mappings.

### STEP 2:
Group words and tags into sentences using `SentenceGetter`, convert tokens and tags into integer index sequences, pad/truncate sequences to a fixed length (`max_len = 50`), and split the data into training (80%) and testing (20%) sets.

### STEP 3:
Implement a custom PyTorch `NERDataset` class and wrap the training and testing splits in `DataLoader` objects with a batch size of 32.

### STEP 4:
Build the `BiLSTMTagger` neural network using an `Embedding` layer, `Dropout` layer, bidirectional `LSTM` layer, and a fully connected (`Linear`) classification layer, then configure `CrossEntropyLoss` and the `Adam` optimizer.

### STEP 5:
Train the BiLSTM model over multiple epochs (`epochs=3`), computing training and validation loss at each epoch, and evaluate token-level predictions on the test set.

### STEP 6:
Plot the training vs. validation loss curve across epochs and run inference on a sample test sentence to compare true and predicted entity tags.

## PROGRAM

### Name: Tharun DP

### Register Number: 212225240172

```python
import warnings
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset

warnings.filterwarnings("ignore", category=DeprecationWarning)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Step 1: Load dataset and create word/tag mappings
data = pd.read_csv("/content/ner_dataset.csv", encoding="latin1").ffill()
words = list(data["Word"].unique())
tags = list(data["Tag"].unique())

if "ENDPAD" not in words:
    words.append("ENDPAD")

word2idx = {w: i + 1 for i, w in enumerate(words)}
tag2idx = {t: i for i, t in enumerate(tags)}
idx2tag = {i: t for t, i in tag2idx.items()}

print("Unique words in corpus:", data["Word"].nunique())
print("Unique tags in corpus:", data["Tag"].nunique())
print("Unique tags are:", tags)


class SentenceGetter:
    def __init__(self, data):
        self.grouped = data.groupby("Sentence #", group_keys=False).apply(
            lambda s: [(w, t) for w, t in zip(s["Word"], s["Tag"])]
        )
        self.sentences = list(self.grouped)


getter = SentenceGetter(data)
sentences = getter.sentences

# Step 2: Convert sentences to index sequences, pad, and split
X = [[word2idx[w] for w, t in s] for s in sentences]
y = [[tag2idx[t] for w, t in s] for s in sentences]

plt.hist([len(s) for s in sentences], bins=50)
plt.show()

max_len = 50
X_pad = pad_sequence(
    [torch.tensor(seq) for seq in X],
    batch_first=True,
    padding_value=word2idx["ENDPAD"],
)
y_pad = pad_sequence(
    [torch.tensor(seq) for seq in y],
    batch_first=True,
    padding_value=tag2idx["O"],
)

X_pad = X_pad[:, :max_len]
y_pad = y_pad[:, :max_len]

X_train, X_test, y_train, y_test = train_test_split(
    X_pad, y_pad, test_size=0.2, random_state=1
)


# Step 3: Define Dataset and DataLoaders
class NERDataset(Dataset):
    def __init__(self, X, y):
        self.X = X
        self.y = y

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return {
            "input_ids": self.X[idx],
            "labels": self.y[idx],
        }


train_loader = DataLoader(NERDataset(X_train, y_train), batch_size=32, shuffle=True)
test_loader = DataLoader(NERDataset(X_test, y_test), batch_size=32, shuffle=False)


# Step 4: Build BiLSTM Model
class BiLSTMTagger(nn.Module):
    def __init__(self, vocab_size, target_size, embedding_dim=50, hidden_dim=100):
        super(BiLSTMTagger, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.dropout = nn.Dropout(0.1)
        self.lstm = nn.LSTM(
            embedding_dim, hidden_dim, batch_first=True, bidirectional=True
        )
        self.fc = nn.Linear(hidden_dim * 2, target_size)

    def forward(self, input_ids):
        x = self.embedding(input_ids)
        x = self.dropout(x)
        x, _ = self.lstm(x)
        return self.fc(x)


model = BiLSTMTagger(len(word2idx) + 1, len(tag2idx)).to(device)
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)


# Step 5: Training and Evaluation Functions
def train_model(model, train_loader, test_loader, loss_fn, optimizer, epochs=3):
    train_losses, val_losses = [], []

    for epoch in range(epochs):
        model.train()
        total_loss = 0

        for batch in train_loader:
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)

            optimizer.zero_grad()
            outputs = model(input_ids)
            loss = loss_fn(outputs.view(-1, len(tag2idx)), labels.view(-1))

            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        train_losses.append(total_loss)

        model.eval()
        val_loss = 0

        with torch.no_grad():
            for batch in test_loader:
                input_ids = batch["input_ids"].to(device)
                labels = batch["labels"].to(device)

                outputs = model(input_ids)
                loss = loss_fn(outputs.view(-1, len(tag2idx)), labels.view(-1))

                val_loss += loss.item()

        val_losses.append(val_loss)
        print(
            f"Epoch {epoch + 1}: Train Loss = {total_loss:.4f}, Val Loss = {val_loss:.4f}"
        )

    return train_losses, val_losses


def evaluate_model(model, test_loader, X_test, y_test):
    model.eval()
    true_tags, pred_tags = [], []

    with torch.no_grad():
        for batch in test_loader:
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)

            outputs = model(input_ids)
            preds = torch.argmax(outputs, dim=-1)

            for i in range(len(labels)):
                for j in range(len(labels[i])):
                    if labels[i][j] != tag2idx["O"]:
                        true_tags.append(idx2tag[labels[i][j].item()])
                        pred_tags.append(idx2tag[preds[i][j].item()])

    print(classification_report(true_tags, pred_tags, zero_division=0))


train_losses, val_losses = train_model(
    model, train_loader, test_loader, loss_fn, optimizer, epochs=3
)
evaluate_model(model, test_loader, X_test, y_test)

# Step 6: Plot Loss Curve and Sample Prediction
print("Name: Sabarish A")
print("Register Number: 212225230232\n")

history_df = pd.DataFrame({"loss": train_losses, "Val_loss": val_losses})
history_df.plot(title="Loss over Epochs")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.grid(True)
plt.show()

i = 125
model.eval()
sample = X_test[i].unsqueeze(0).to(device)
output = model(sample)
preds = torch.argmax(output, dim=-1).squeeze().cpu().numpy()
true = y_test[i].numpy()

print("Name: Sabarish A")
print("Register Number: 212225230232\n")

print("{:<15} {:<10} {}".format("Word", "True", "Pred"))
print("-" * 40)

for w_id, true_tag, pred_tag in zip(X_test[i], y_test[i], preds):
    if w_id.item() != word2idx["ENDPAD"]:
        word = words[w_id.item() - 1]
        true_label = tags[true_tag.item()]
        pred_label = tags[pred_tag]
        print(f"{word:<15} {true_label:<10} {pred_label}")
```

### OUTPUT

## Loss Vs Epoch Plot

<img width="775" height="780" alt="Screenshot 2026-11-30 111413" src="https://github.com/user-attachments/assets/5922915e-fe10-4a0a-9713-2c4632f3f9ae" />

Loss Vs Epoch Plot

### Sample Text Prediction
<img width="1185" height="835" alt="Screenshot 2026-11-30 111424" src="https://github.com/user-attachments/assets/80ebcf31-9c76-471d-96dd-0d29ded37241" />


## RESULT
Thus, an LSTM-based model for recognizing the named entities in the text has been developed successfully.
