import os
#import importlib.util
import random
#from pathlib import Path
#from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
#from multiprocessing import get_context
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import torch
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from imbd import load_imdb

def select_best_device():
    if torch.cuda.is_available():
        return torch.device("cuda"), "cuda"
    return torch.device("cpu"), "cpu"

device, device_type = select_best_device()

(x_train, y_train), (x_val, y_val), (i2w, w2i), numcls = load_imdb(final=False)
input_dim = len(i2w) + 1
output_dim = numcls



def create_batches(x, y, batch_size=32):
    batches = []
    for i in range(0, len(x), batch_size):
        x_batch = x[i:i+batch_size]
        y_batch = y[i:i+batch_size]
        max_len = max(len(seq) for seq in x_batch)
        x_batch_padded = [seq + [0]*(max_len - len(seq)) for seq in x_batch]
        batches.append((x_batch_padded, y_batch))
    return batches

batch_size = 128 
train_batches = create_batches(x_train, y_train, batch_size=batch_size)
val_batches = create_batches(x_val, y_val, batch_size=batch_size)
max_seq_len = max(max(len(seq) for seq in x_train), max(len(seq) for seq in x_val))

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



def create_adam_optimizer(parameters, lr):
    if torch.cuda.is_available():
        try:
            return torch.optim.Adam(parameters, lr=lr, fused=True)
        except TypeError:
            pass
    return torch.optim.Adam(parameters, lr=lr)

def use_mixed_precision(run_device):
    return run_device.type == "cuda"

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
    def __init__(self, input_dim, hidden_dim, output_dim, max_position_embeddings, num_layers=2):
        super().__init__()
        self.embedding = torch.nn.Embedding(input_dim, hidden_dim)
        self.position_embedding = torch.nn.Embedding(max_position_embeddings, hidden_dim)
        self.attention_layers = torch.nn.ModuleList([FullAttention(hidden_dim) for _ in range(num_layers)])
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
        
        # Pass through each attention layer with residual connections
        attended = embedded
        for attention in self.attention_layers:
            attended = attention(attended, valid_mask) #+ attention 
        
        attended = attended * valid_mask.unsqueeze(-1)

        # Select pooling: take the first valid token representation from each sequence.
        first_valid_idx = valid_mask.long().argmax(dim=1)
        batch_indices = torch.arange(x.size(0), device=x.device)
        pooled = attended[batch_indices, first_valid_idx]

        return self.linear(pooled)


#Train full attention model
hidden_dim = 256
num_epochs = 15
num_runs = 15
train = True


def train_and_evaluate_single_run(run_index):
    model_full_attention = SimpleNNFullAttention(
        input_dim,
        hidden_dim,
        output_dim,
        max_position_embeddings=max_seq_len,
    ).to(device)

    criterion = torch.nn.CrossEntropyLoss()
    optimizer = create_adam_optimizer(model_full_attention.parameters(), lr=0.001)
    optimizer.zero_grad()

    epoch_losses = []
    for epoch in range(num_epochs):
        model_full_attention.train()
        total_loss = 0
        for x_batch, y_batch in train_tensors:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)
            optimizer.zero_grad()
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_mixed_precision(device)):
                outputs = model_full_attention(x_batch)
                loss = criterion(outputs, y_batch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        avg_loss = total_loss / len(train_tensors)
        epoch_losses.append(avg_loss)
        print(f"Run {run_index}/{num_runs} - Epoch {epoch+1}/{num_epochs}, Average Loss: {avg_loss:.4f}")

    model_full_attention.eval()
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

    model_path = f"simple_nn_full_attention_run_{run_index:02d}.pt"
    torch.save(model_full_attention.state_dict(), model_path)

    run_loss_csv_path = f"simple_nn_full_attention_training_loss_run_{run_index:02d}.csv"
    run_metrics = np.column_stack((np.arange(1, num_epochs + 1), np.array(epoch_losses)))
    np.savetxt(run_loss_csv_path, run_metrics, delimiter=",", header="epoch,loss", comments="")

    run_loss_plot_path = f"simple_nn_full_attention_training_loss_run_{run_index:02d}.png"
    plt.figure(figsize=(8, 5))
    plt.plot(range(1, num_epochs + 1), epoch_losses, marker="o")
    plt.title(f"Full Attention Training Loss (Run {run_index})")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(run_loss_plot_path, dpi=150)
    plt.close()

    print(f"Run {run_index}/{num_runs} Validation Accuracy: {accuracy:.4f}")
    print(f"Saved run loss metrics to: {run_loss_csv_path}")
    print(f"Saved run loss plot to: {run_loss_plot_path}")
    print(f"Saved run model to: {model_path}")

    return epoch_losses, accuracy


if train == True:
    print("\nTraining full attention model across multiple runs")
    all_run_losses = []
    run_accuracies = []

    for run_idx in range(1, num_runs + 1):
        run_losses, run_acc = train_and_evaluate_single_run(run_idx)
        all_run_losses.append(run_losses)
        run_accuracies.append(run_acc)

    summary_csv_path = "simple_nn_full_attention_runs_summary.csv"
    summary_metrics = np.column_stack((np.arange(1, num_runs + 1), np.array(run_accuracies)))
    np.savetxt(summary_csv_path, summary_metrics, delimiter=",", header="run,validation_accuracy", comments="")

    losses_matrix = np.array(all_run_losses)
    mean_loss = losses_matrix.mean(axis=0)
    std_loss = losses_matrix.std(axis=0)
    epochs = np.arange(1, num_epochs + 1)

    loss_plot_path = "simple_nn_full_attention_training_loss_all_runs.png"
    plt.figure(figsize=(8, 5))
    for run_idx in range(num_runs):
        plt.plot(epochs, losses_matrix[run_idx], alpha=0.25)
    plt.plot(epochs, mean_loss, color="black", linewidth=2, label="Mean loss")
    plt.fill_between(epochs, mean_loss - std_loss, mean_loss + std_loss, color="black", alpha=0.15, label="±1 std")
    plt.title("Full Attention Training Loss Across 15 Runs")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(loss_plot_path, dpi=150)
    plt.close()

    acc_plot_path = "simple_nn_full_attention_validation_accuracy_15_runs.png"
    plt.figure(figsize=(8, 5))
    plt.plot(np.arange(1, num_runs + 1), run_accuracies, marker="o")
    plt.title("Validation Accuracy Across 15 Runs")
    plt.xlabel("Run")
    plt.ylabel("Validation Accuracy")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(acc_plot_path, dpi=150)
    plt.close()

    print(f"Saved runs summary to: {summary_csv_path}")
    print(f"Saved all-runs loss plot to: {loss_plot_path}")
    print(f"Saved run-accuracy plot to: {acc_plot_path}")
    print(f"Validation Accuracy Mean: {np.mean(run_accuracies):.4f} | Std: {np.std(run_accuracies):.4f}")


    