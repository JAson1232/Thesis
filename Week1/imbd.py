from data_trf import load_imdb
import os
import pandas as pd
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import torch
import visualtorch
from matplotlib import pyplot as plt
import wandb

run = wandb.init(
    # Set the wandb entity where your project will be logged (generally your team name).
    entity="jason-stuff",
    # Set the wandb project where this run will be logged.
    project="Collective",
    # Track hyperparameters and run metadata.
    config={
        "learning_rate": 0.001,
        "architecture": "SimpleNN + attention variants",
        "dataset": "IMDB Reviews",
        "epochs": 5,
    },
)


def wandb_log(metrics):
    if wandb.run is not None:
        wandb.log(metrics)

(x_train, y_train), (x_val, y_val), (i2w, w2i), numcls = load_imdb(final=False)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")


#Create batches of 32 samples with padding
def create_batches(x, y, batch_size=32):
    batches = []
    for i in range(0, len(x), batch_size):
        x_batch = x[i:i+batch_size]
        y_batch = y[i:i+batch_size]
        max_len = max(len(seq) for seq in x_batch)
        x_batch_padded = [seq + [0]*(max_len - len(seq)) for seq in x_batch]
        batches.append((x_batch_padded, y_batch))
    return batches

batch_size = 32
train_batches = create_batches(x_train, y_train, batch_size=batch_size)
val_batches = create_batches(x_val, y_val, batch_size=batch_size)

wandb_log(
    {
        "setup/batch_size": batch_size,
        "setup/train_batches": len(train_batches),
        "setup/val_batches": len(val_batches),
    }
)

print(f"Number of training batches: {len(train_batches)}")
print(f"Number of validation batches: {len(val_batches)}")

#Print sample batch
x_batch, y_batch = train_batches[0]
print("Sample batch of input sequences (padded):")
for seq in x_batch[:5]:
    print([i2w[w] for w in seq])
print("Sample batch of labels:")
print(y_batch[:5])


#Convert batches to tensors
train_tensors = [(torch.tensor(x, dtype=torch.long),torch.tensor(y, dtype=torch.long),) for x, y in train_batches]
val_tensors = [(torch.tensor(x, dtype=torch.long),torch.tensor(y, dtype=torch.long),) for x, y in val_batches]
print("Sample batch of input tensors:")
print(train_tensors[0][0][:5])
print("Sample batch of label tensors:")
print(train_tensors[0][1][:5])


def decode_review(token_ids):
    decoded_tokens = []
    for token_id in token_ids:
        token_id = int(token_id)
        if token_id == 0:
            continue
        if 0 <= token_id < len(i2w):
            decoded_tokens.append(str(i2w[token_id]))
        else:
            decoded_tokens.append("<unk>")
    return " ".join(decoded_tokens)


#NN model
class SimpleNN(torch.nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, type_of_pooling : int,max_seq_len: int):
        super().__init__()
        self.embedding = torch.nn.Embedding(input_dim, hidden_dim, padding_idx=0)
        self.position_embedding = torch.nn.Embedding(max_seq_len, hidden_dim)
        self.linear = torch.nn.Linear(hidden_dim, output_dim)
        self.type_of_pooling = type_of_pooling

    def forward(self, x):
        assert x.dim() == 2, "Input should be of shape (batch_size, seq_len)"
        x = x.long()
        batch_size, seq_len = x.shape
        if seq_len > self.position_embedding.num_embeddings:
            raise ValueError(
                f"Sequence length {seq_len} exceeds max_seq_len "
                f"{self.position_embedding.num_embeddings}"
            )

        positions = torch.arange(seq_len, device=x.device).unsqueeze(0).expand(batch_size, -1)
        embedded = self.embedding(x) + self.position_embedding(positions)
        valid_mask = (x != 0).unsqueeze(-1)

        if self.type_of_pooling == 1:
            pooled = (embedded * valid_mask).sum(dim=1) / valid_mask.sum(dim=1).clamp_min(1)
        elif self.type_of_pooling == 2:
            pooled = embedded.masked_fill(~valid_mask, float("-inf")).max(dim=1).values
        elif self.type_of_pooling == 3:
            pooled = embedded.masked_fill(~valid_mask, float("inf")).min(dim=1).values
        else:
            raise ValueError(f"Unsupported pooling type: {self.type_of_pooling}")
            
        return self.linear(pooled)

class SelfAttention(torch.nn.Module):
    def forward(self, x):
        scale = x.size(-1) ** -0.5
        scores = torch.matmul(x, x.transpose(1, 2)) * scale
        weights = torch.softmax(scores, dim=-1)
        return torch.matmul(weights, x)
    
class SimpleNNFullAttention(torch.nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, max_position_embeddings):
        super().__init__()
        self.embedding = torch.nn.Embedding(input_dim, hidden_dim)
        self.position_embedding = torch.nn.Embedding(max_position_embeddings, hidden_dim)
        self.attention = SelfAttention()
        self.linear = torch.nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        x = x.long()
        seq_len = x.size(1)
        if seq_len > self.position_embedding.num_embeddings:
            raise ValueError(
                f"Sequence length {seq_len} exceeds max_position_embeddings "
                f"{self.position_embedding.num_embeddings}"
            )
        positions = torch.arange(seq_len, device=x.device).unsqueeze(0).expand(x.size(0), -1)
        embedded = self.embedding(x) + self.position_embedding(positions)
        valid_mask = x != 0
        attended = self.attention(embedded, valid_mask)
        attended = attended * valid_mask.unsqueeze(-1)
        pooled = attended.sum(dim=1) / valid_mask.sum(dim=1, keepdim=True).clamp_min(1)
        return self.linear(pooled)

input_dim = len(i2w) + 1  # Vocabulary size + 1 for padding
hidden_dim = 256
output_dim = numcls
model = SimpleNN(input_dim, hidden_dim, output_dim,1, max_seq_len=2048*2).to(device)
print(model) #Show architecture

pooling_names = {1: "mean", 2: "max", 3: "min"}
models = [
    SimpleNN(input_dim, hidden_dim, output_dim, 1, max_seq_len=2048*2).to(device),
    SimpleNN(input_dim, hidden_dim, output_dim, 2, max_seq_len=2048*2).to(device),
    SimpleNN(input_dim, hidden_dim, output_dim, 3, max_seq_len=2048*2).to(device),
]

#Train the 3 models, each with a different type_of_pooling and save the results
num_epochs = 5
train = True
if train == True:
    for model in models:
        pooling_name = pooling_names[model.type_of_pooling]
        print(f"\nTraining model with {pooling_name} pooling")
        criterion = torch.nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        wandb_log(
            {
                "pooling/model": pooling_name,
                "pooling/embedding_dim": hidden_dim,
                "pooling/num_epochs": num_epochs,
            }
        )
        optimizer.zero_grad()
        for epoch in range(num_epochs):
            model.train()
            total_loss = 0
            shuffled_indices = torch.randperm(len(train_tensors)).tolist()
            for idx in shuffled_indices:
                x_batch, y_batch = train_tensors[idx]
                x_batch = x_batch.to(device)
                y_batch = y_batch.to(device)
                optimizer.zero_grad()
                outputs = model(x_batch)
                loss = criterion(outputs, y_batch)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
            avg_loss = total_loss / len(train_tensors)
            print(f"[{pooling_name}] Epoch {epoch+1}/{num_epochs}, Average Loss: {avg_loss:.4f}")
            wandb_log(
                {
                    "pooling/epoch": epoch + 1,
                    f"pooling/{pooling_name}/train_loss": avg_loss,
                }
            )

        model_path = f"simple_nn_{pooling_name}.pt"
        torch.save(model.state_dict(), model_path)
        model.eval()
        dummy_input = torch.randint(
            low=0,
            high=input_dim,
            size=(1, train_tensors[0][0].shape[1]),
            dtype=torch.long,
            device=device,
        )
        onnx_path = f"simple_nn_{pooling_name}.onnx"
        torch.onnx.export(
            model,
            dummy_input,
            onnx_path,
            input_names=["input_ids"],
            output_names=["logits"],
            dynamic_axes={"input_ids": {0: "batch_size", 1: "seq_len"}, "logits": {0: "batch_size"}},
            opset_version=17,
        )
        print(f"Saved model to {model_path}")
        print(f"Exported ONNX model to {onnx_path}")

        correct, total = 0, 0
        with torch.no_grad():
            for x_batch, y_batch in val_tensors:
                x_batch = x_batch.to(device)
                y_batch = y_batch.to(device)
                outputs = model(x_batch)
                _, predicted = torch.max(outputs, 1)
                total += y_batch.size(0)
                correct += (predicted == y_batch).sum().item()
        accuracy = correct / total
        print(f"[{pooling_name}] Validation Accuracy: {accuracy:.4f}")
        wandb_log({f"pooling/{pooling_name}/val_accuracy": accuracy})

#Train self attention model
hidden_dim = 256 #BEST: 256
num_epochs =5 #BEST: 5
model_attention = SimpleNNFullAttention(input_dim, hidden_dim, output_dim, max_position_embeddings=528).to(device)
train = False
if train == True:
    print("\nTraining model with self attention")
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model_attention.parameters(), lr=0.001)
    wandb_log(
        {
            "self_attention/embedding_dim": hidden_dim,
            "self_attention/num_epochs": num_epochs,
        }
    )
    optimizer.zero_grad()
    for epoch in range(num_epochs):
        model_attention.train()
        total_loss = 0
        shuffled_indices = torch.randperm(len(train_tensors)).tolist()
        for idx in shuffled_indices:
            x_batch, y_batch = train_tensors[idx]
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)
            optimizer.zero_grad()
            outputs = model_attention(x_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        avg_loss = total_loss / len(train_tensors)
        print(f"Epoch {epoch+1}/{num_epochs}, Average Loss: {avg_loss:.4f}")
        wandb_log(
            {
                "self_attention/epoch": epoch + 1,
                "self_attention/train_loss": avg_loss,
            }
        )

    model_path = f"simple_nn_attention.pt"
    torch.save(model_attention.state_dict(), model_path)
    model_attention.eval()
    dummy_input = torch.randint(
        low=0,
        high=input_dim,
        size=(1, train_tensors[0][0].shape[1]),
        dtype=torch.long,
        device=device,
    )
    onnx_path = f"simple_nn_attention.onnx"
    torch.onnx.export(
        model_attention,
        dummy_input,
        onnx_path,
        input_names=["input_ids"],
        output_names=["logits"],
        dynamic_axes={"input_ids": {0: "batch_size", 1: "seq_len"}, "logits": {0: "batch_size"}},
        opset_version=17,
    )
    print(f"Saved model to {model_path}")
    print(f"Exported ONNX model to {onnx_path}")

    misclassified_reviews = []
    correct, total = 0, 0
    with torch.no_grad():
        for batch_idx, (x_batch, y_batch) in enumerate(val_tensors):
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)
            outputs = model_attention(x_batch)
            _, predicted = torch.max(outputs, 1)
            total += y_batch.size(0)
            correct += (predicted == y_batch).sum().item()

            wrong_mask = predicted != y_batch
            if wrong_mask.any():
                wrong_indices = wrong_mask.nonzero(as_tuple=False).squeeze(1).tolist()
                for idx in wrong_indices:
                    misclassified_reviews.append(
                        {
                            "batch_index": batch_idx,
                            "sample_index": idx,
                            "true_label": int(y_batch[idx].item()),
                            "predicted_label": int(predicted[idx].item()),
                            "review_text": decode_review(x_batch[idx].cpu().tolist()),
                        }
                    )
    accuracy = correct / total
    print(f"Validation Accuracy: {accuracy:.4f}")
    wandb_log({"self_attention/val_accuracy": accuracy})

    os.makedirs("misclassified_reviews", exist_ok=True)
    misclassified_path = os.path.join("misclassified_reviews", "self_attention_misclassified.csv")
    pd.DataFrame(misclassified_reviews).to_csv(misclassified_path, index=False)
    print(f"Saved misclassified reviews to {misclassified_path}")
    
    
    

#Full Attention model
class FullAttention(torch.nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.query = torch.nn.Linear(hidden_dim, hidden_dim)
        self.key = torch.nn.Linear(hidden_dim, hidden_dim)
        self.value = torch.nn.Linear(hidden_dim, hidden_dim)
        self.scale = hidden_dim ** -0.5

    def forward(self, x, pad_mask=None):
        q = self.query(x)
        k = self.key(x)
        v = self.value(x)

        scores = torch.matmul(q, k.transpose(1, 2)) * self.scale
        if pad_mask is not None:
            scores = scores.masked_fill(~pad_mask.unsqueeze(1), -1e9)
        weights = torch.softmax(scores, dim=-1)
        return torch.matmul(weights, v)
    
class SimpleNNFullAttention(torch.nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.embedding = torch.nn.Embedding(input_dim, hidden_dim)
        self.attention = FullAttention(hidden_dim)
        self.linear = torch.nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        x = x.long()
        embedded = self.embedding(x)
        valid_mask = x != 0
        attended = self.attention(embedded, valid_mask)
        attended = attended * valid_mask.unsqueeze(-1)
        pooled = attended.sum(dim=1) / valid_mask.sum(dim=1, keepdim=True).clamp_min(1)
        return self.linear(pooled)
    

#Train full attention model
hidden_dim = 256
num_epochs =10
model_full_attention = SimpleNNFullAttention(input_dim, hidden_dim, output_dim).to(device)
train = False
if train == True:
    print("\nTraining model with full attention")
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model_full_attention.parameters(), lr=0.001)
    wandb_log(
        {
            "full_attention/embedding_dim": hidden_dim,
            "full_attention/num_epochs": num_epochs,
        }
    )
    optimizer.zero_grad()
    for epoch in range(num_epochs):
        model_full_attention.train()
        total_loss = 0
        shuffled_indices = torch.randperm(len(train_tensors)).tolist()
        for idx in shuffled_indices:
            x_batch, y_batch = train_tensors[idx]
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)
            optimizer.zero_grad()
            outputs = model_full_attention(x_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        avg_loss = total_loss / len(train_tensors)
        print(f"Epoch {epoch+1}/{num_epochs}, Average Loss: {avg_loss:.4f}")
        wandb_log(
            {
                "full_attention/epoch": epoch + 1,
                "full_attention/train_loss": avg_loss,
            }
        )

    model_path = f"simple_nn_full_attention.pt"
    torch.save(model_full_attention.state_dict(), model_path)
    model_full_attention.eval()
    dummy_input = torch.randint(
        low=0,
        high=input_dim,
        size=(1, train_tensors[0][0].shape[1]),
        dtype=torch.long,
        device=device,
    )
    onnx_path = f"simple_nn_full_attention.onnx"
    torch.onnx.export(
        model_full_attention,
        dummy_input,
        onnx_path,
        input_names=["input_ids"],
        output_names=["logits"],
        dynamic_axes={"input_ids": {0: "batch_size", 1: "seq_len"}, "logits": {0: "batch_size"}},
        opset_version=17,
    )
    print(f"Saved model to {model_path}")
    print(f"Exported ONNX model to {onnx_path}")
    
    #Evaluate full attention model
    correct, total = 0, 0
    with torch.no_grad():
        for x_batch, y_batch in val_tensors:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)
            outputs = model_full_attention(x_batch)
            _, predicted = torch.max(outputs, 1)
            total += y_batch.size(0)
            correct += (predicted == y_batch).sum().item()
    accuracy = correct / total
    print(f"Validation Accuracy: {accuracy:.4f}")
    wandb_log({"full_attention/val_accuracy": accuracy})


if wandb.run is not None:
    wandb.finish()