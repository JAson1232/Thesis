import os
import importlib.util
import random
from pathlib import Path
from data_trf import load_imdb
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from multiprocessing import get_context
import pandas as pd
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import torch
from matplotlib import pyplot as plt
import numpy as np

try:
    import torch_xla.core.xla_model as xm
    XLA_AVAILABLE = True
except ImportError:
    xm = None
    XLA_AVAILABLE = False


GLOBAL_SEED = 42
STRICT_REPRODUCIBILITY = False


def configure_cuda_speedups(strict_reproducibility: bool = STRICT_REPRODUCIBILITY):
    if not torch.cuda.is_available():
        return

    torch.backends.cuda.matmul.allow_tf32 = True
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.allow_tf32 = True
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("high")

    if hasattr(torch.backends, "cudnn"):
        if strict_reproducibility:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        else:
            torch.backends.cudnn.deterministic = False
            torch.backends.cudnn.benchmark = True


def set_global_seed(seed: int = GLOBAL_SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if STRICT_REPRODUCIBILITY and hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


set_global_seed(GLOBAL_SEED)
configure_cuda_speedups(STRICT_REPRODUCIBILITY)


def create_adam_optimizer(parameters, lr):
    if torch.cuda.is_available():
        try:
            return torch.optim.Adam(parameters, lr=lr, fused=True)
        except TypeError:
            pass
    return torch.optim.Adam(parameters, lr=lr)


def use_mixed_precision(run_device):
    return run_device.type == "cuda"


(x_train, y_train), (x_val, y_val), (i2w, w2i), numcls = load_imdb(final=False)

def select_best_device():
    if torch.cuda.is_available():
        return torch.device("cuda"), "cuda"
    if XLA_AVAILABLE:
        return xm.xla_device(), "xla"
    return torch.device("cpu"), "cpu"


device, device_type = select_best_device()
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

batch_size = 128 if device_type == "cuda" else 32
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
    def __init__(self, input_dim, hidden_dim, output_dim, type_of_pooling : int, max_seq_len: int):
        super().__init__()
        self.embedding = torch.nn.Embedding(input_dim, hidden_dim)
        self.position_embedding = torch.nn.Embedding(max_seq_len, hidden_dim)
        self.linear = torch.nn.Linear(hidden_dim, output_dim)
        self.type_of_pooling = type_of_pooling

    def forward(self, x):
        assert x.dim() == 2, "Input should be of shape (batch_size, seq_len)"
        x = x.long()
        batch_size, seq_len = x.shape
        if seq_len > self.position_embedding.num_embeddings:
            raise ValueError(
                f"Sequence length {seq_len} exceeds max positions "
                f"{self.position_embedding.num_embeddings}"
            )
        
        positions = torch.arange(seq_len, device=x.device).unsqueeze(0).expand(batch_size, -1)

        token_emb = self.embedding(x)                      # (B, T, D)
        pos_emb = self.position_embedding(positions)       # (B, T, D)
        embedded = token_emb + pos_emb                     # (B, T, D)

        valid_mask = (x != 0).unsqueeze(-1)                # (B, T, 1)

        if self.type_of_pooling == 1:  # masked mean
            pooled = (embedded * valid_mask).sum(dim=1) / valid_mask.sum(dim=1).clamp_min(1)
        elif self.type_of_pooling == 2:  # masked max
            pooled = embedded.masked_fill(~valid_mask, float("-inf")).max(dim=1).values
        elif self.type_of_pooling == 3:  # masked min
            pooled = embedded.masked_fill(~valid_mask, float("inf")).min(dim=1).values
        else:
            raise ValueError(f"Unknown pooling type: {self.type_of_pooling}")

        return self.linear(pooled)

class SelfAttention(torch.nn.Module):
    def forward(self, x):
        scores = torch.matmul(x, x.transpose(1, 2))
        weights = torch.softmax(scores, dim=-1)
        return torch.matmul(weights, x)
    
class SimpleNNAttention(torch.nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.embedding = torch.nn.Embedding(input_dim, hidden_dim)
        self.attention = SelfAttention()
        self.linear = torch.nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        x = x.long()
        embedded = self.embedding(x)
        attended = self.attention(embedded)
        pooled = attended.mean(dim=1)
        return self.linear(pooled)

input_dim = len(i2w) + 1  # Vocabulary size + 1 for padding
hidden_dim = 50
output_dim = numcls
model = SimpleNN(input_dim, hidden_dim, output_dim,1, max_seq_len=528).to(device)
print(model) #Show architecture

pooling_names = {1: "mean", 2: "max", 3: "min"}
models = [
    SimpleNN(input_dim, hidden_dim, output_dim, 1, max_seq_len=528).to(device),
    SimpleNN(input_dim, hidden_dim, output_dim, 2, max_seq_len=528).to(device),
    SimpleNN(input_dim, hidden_dim, output_dim, 3, max_seq_len=528).to(device),
]

#Train the 3 models, each with a different type_of_pooling and save the results
num_epochs = 5
train = False
if train == True:
    for model in models:
        pooling_name = pooling_names[model.type_of_pooling]
        print(f"\nTraining model with {pooling_name} pooling")
        criterion = torch.nn.CrossEntropyLoss()
        optimizer = create_adam_optimizer(model.parameters(), lr=0.001)
        optimizer.zero_grad()
        for epoch in range(num_epochs):
            model.train()
            total_loss = 0
            for x_batch, y_batch in train_tensors:
                x_batch = x_batch.to(device)
                y_batch = y_batch.to(device)
                optimizer.zero_grad()
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_mixed_precision(device)):
                    outputs = model(x_batch)
                    loss = criterion(outputs, y_batch)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
            avg_loss = total_loss / len(train_tensors)
            print(f"[{pooling_name}] Epoch {epoch+1}/{num_epochs}, Average Loss: {avg_loss:.4f}")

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

#Train self attention model
hidden_dim = 256 #BEST: 256
num_epochs =5 #BEST: 5
model_attention = SimpleNNAttention(input_dim, hidden_dim, output_dim).to(device)
train = False
if train == True:
    print("\nTraining model with self attention")
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = create_adam_optimizer(model_attention.parameters(), lr=0.001)
    optimizer.zero_grad()
    for epoch in range(num_epochs):
        model_attention.train()
        total_loss = 0
        for x_batch, y_batch in train_tensors:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)
            optimizer.zero_grad()
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_mixed_precision(device)):
                outputs = model_attention(x_batch)
                loss = criterion(outputs, y_batch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        avg_loss = total_loss / len(train_tensors)
        print(f"Epoch {epoch+1}/{num_epochs}, Average Loss: {avg_loss:.4f}")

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
    def __init__(self, input_dim, hidden_dim, output_dim, max_position_embeddings):
        super().__init__()
        self.embedding = torch.nn.Embedding(input_dim, hidden_dim)
        self.position_embedding = torch.nn.Embedding(max_position_embeddings, hidden_dim)
        self.attention = FullAttention(hidden_dim)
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


def train_one_model(model, train_data, epochs, lr, run_device):
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = create_adam_optimizer(model.parameters(), lr=lr)
    for _ in range(epochs):
        model.train()
        for x_batch, y_batch in train_data:
            x_batch = x_batch.to(run_device, non_blocking=use_mixed_precision(run_device))
            y_batch = y_batch.to(run_device, non_blocking=use_mixed_precision(run_device))
            optimizer.zero_grad()
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_mixed_precision(run_device)):
                outputs = model(x_batch)
                loss = criterion(outputs, y_batch)
            loss.backward()
            if XLA_AVAILABLE and str(run_device).startswith("xla"):
                xm.optimizer_step(optimizer, barrier=False)
                xm.mark_step()
            else:
                optimizer.step()


def evaluate_model_accuracy(model, val_data, run_device):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for x_batch, y_batch in val_data:
            x_batch = x_batch.to(run_device, non_blocking=use_mixed_precision(run_device))
            y_batch = y_batch.to(run_device, non_blocking=use_mixed_precision(run_device))
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_mixed_precision(run_device)):
                outputs = model(x_batch)
            _, predicted = torch.max(outputs, 1)
            total += y_batch.size(0)
            correct += (predicted == y_batch).sum().item()
    return correct / max(total, 1)


def run_single_dimension_experiment(emb_dim, epochs, lr, run_device_type="cpu"):
    dim_seed = GLOBAL_SEED + emb_dim
    set_global_seed(dim_seed)
    full_attention_epochs = max(epochs, 10)

    if run_device_type == "cpu":
        torch.set_num_threads(1)
        if hasattr(torch, "set_num_interop_threads"):
            torch.set_num_interop_threads(1)

    if run_device_type in ("xla", "tpu") and XLA_AVAILABLE:
        run_device = xm.xla_device()
    else:
        run_device = torch.device(run_device_type)

    mean_acc = float("nan")
    max_acc = float("nan")
    min_acc = float("nan")
    self_acc = float("nan")
    full_acc = float("nan")

    try:
        set_global_seed(dim_seed)
        mean_model = SimpleNN(input_dim, emb_dim, output_dim, 1).to(run_device)
        train_one_model(mean_model, train_tensors, epochs=epochs, lr=lr, run_device=run_device)
        mean_acc = evaluate_model_accuracy(mean_model, val_tensors, run_device=run_device)
        del mean_model
    except RuntimeError as exc:
        print(f"Mean-pooling failed at emb_dim={emb_dim}: {exc}")

    if run_device.type == "cuda":
        torch.cuda.empty_cache()

    try:
        set_global_seed(dim_seed)
        max_model = SimpleNN(input_dim, emb_dim, output_dim, 2).to(run_device)
        train_one_model(max_model, train_tensors, epochs=epochs, lr=lr, run_device=run_device)
        max_acc = evaluate_model_accuracy(max_model, val_tensors, run_device=run_device)
        del max_model
    except RuntimeError as exc:
        print(f"Max-pooling failed at emb_dim={emb_dim}: {exc}")

    if run_device.type == "cuda":
        torch.cuda.empty_cache()

    try:
        set_global_seed(dim_seed)
        min_model = SimpleNN(input_dim, emb_dim, output_dim, 3).to(run_device)
        train_one_model(min_model, train_tensors, epochs=epochs, lr=lr, run_device=run_device)
        min_acc = evaluate_model_accuracy(min_model, val_tensors, run_device=run_device)
        del min_model
    except RuntimeError as exc:
        print(f"Min-pooling failed at emb_dim={emb_dim}: {exc}")

    try:
        set_global_seed(dim_seed)
        self_model = SimpleNNAttention(input_dim, emb_dim, output_dim).to(run_device)
        train_one_model(self_model, train_tensors, epochs=epochs, lr=lr, run_device=run_device)
        self_acc = evaluate_model_accuracy(self_model, val_tensors, run_device=run_device)
        del self_model
    except RuntimeError as exc:
        print(f"Self-attention failed at emb_dim={emb_dim}: {exc}")

    if run_device.type == "cuda":
        torch.cuda.empty_cache()

    try:
        set_global_seed(dim_seed)
        full_model = SimpleNNFullAttention(
            input_dim,
            emb_dim,
            output_dim,
            max_position_embeddings=max_seq_len,
        ).to(run_device)
        train_one_model(
            full_model,
            train_tensors,
            epochs=full_attention_epochs,
            lr=lr,
            run_device=run_device,
        )
        full_acc = evaluate_model_accuracy(full_model, val_tensors, run_device=run_device)
        del full_model
    except RuntimeError as exc:
        print(f"Full-attention failed at emb_dim={emb_dim}: {exc}")

    if run_device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "embedding_dim": emb_dim,
        "mean_pool_accuracy": mean_acc,
        "max_pool_accuracy": max_acc,
        "min_pool_accuracy": min_acc,
        "self_attention_accuracy": self_acc,
        "full_attention_accuracy": full_acc,
    }


def run_embedding_dimension_experiment(
    embedding_dims,
    epochs=5,
    lr=0.001,
    output_dir="embedding_dim_experiment",
    parallel=False,
    max_workers=2,
    parallel_device="cpu",
    mp_start_method="spawn",
    parallel_backend="thread",
):
    os.makedirs(output_dir, exist_ok=True)
    records = []

    if parallel and parallel_device in ("cuda", "xla", "tpu"):
        print(
            f"Parallel mode disabled for accelerator device '{parallel_device}' for stability; running sequentially."
        )
        parallel = False

    if parallel:
        print(
            f"Running parallel experiments with max_workers={max_workers} "
            f"on device='{parallel_device}' using backend='{parallel_backend}'"
        )
        try:
            executor_kwargs = {"max_workers": max_workers}
            executor_cls = ThreadPoolExecutor
            if parallel_backend == "process":
                executor_cls = ProcessPoolExecutor
                executor_kwargs["mp_context"] = get_context(mp_start_method)

            with executor_cls(**executor_kwargs) as executor:
                future_to_dim = {
                    executor.submit(
                        run_single_dimension_experiment,
                        emb_dim,
                        epochs,
                        lr,
                        parallel_device,
                    ): emb_dim
                    for emb_dim in embedding_dims
                }
                for future in as_completed(future_to_dim):
                    emb_dim = future_to_dim[future]
                    try:
                        result = future.result()
                        records.append(result)
                        print(
                            f"[Done] emb_dim={emb_dim} | "
                            f"mean={result['mean_pool_accuracy']:.4f} | "
                            f"max={result['max_pool_accuracy']:.4f} | "
                            f"min={result['min_pool_accuracy']:.4f} | "
                            f"self={result['self_attention_accuracy']:.4f} | "
                            f"full={result['full_attention_accuracy']:.4f}"
                        )
                    except Exception as exc:
                        print(f"Experiment failed at emb_dim={emb_dim}: {exc}")
                        records.append(
                            {
                                "embedding_dim": emb_dim,
                                "mean_pool_accuracy": float("nan"),
                                "max_pool_accuracy": float("nan"),
                                "min_pool_accuracy": float("nan"),
                                "self_attention_accuracy": float("nan"),
                                "full_attention_accuracy": float("nan"),
                            }
                        )
        except Exception as exc:
            print(f"Parallel mode failed ({exc}), falling back to sequential mode.")
            parallel = False

    if not parallel:
        for emb_dim in embedding_dims:
            print(f"\n[Experiment] Embedding dimension: {emb_dim}")
            result = run_single_dimension_experiment(
                emb_dim=emb_dim,
                epochs=epochs,
                lr=lr,
                run_device_type=device.type,
            )
            records.append(result)
            print(f"Mean pooling accuracy: {result['mean_pool_accuracy']:.4f}")
            print(f"Max pooling accuracy: {result['max_pool_accuracy']:.4f}")
            print(f"Min pooling accuracy: {result['min_pool_accuracy']:.4f}")
            print(f"Self-attention accuracy: {result['self_attention_accuracy']:.4f}")
            print(f"Full-attention accuracy: {result['full_attention_accuracy']:.4f}")

    records = sorted(records, key=lambda row: row["embedding_dim"])

    results_df = pd.DataFrame(records)
    csv_path = os.path.join(output_dir, "embedding_dim_accuracy.csv")
    results_df.to_csv(csv_path, index=False)
    print(f"Saved experiment results to {csv_path}")

    plt.figure(figsize=(12, 6))
    plt.plot(
        results_df["embedding_dim"],
        results_df["mean_pool_accuracy"],
        marker="^",
        linewidth=1.0,
        label="Mean Pooling",
    )
    plt.plot(
        results_df["embedding_dim"],
        results_df["max_pool_accuracy"],
        marker="v",
        linewidth=1.0,
        label="Max Pooling",
    )
    plt.plot(
        results_df["embedding_dim"],
        results_df["min_pool_accuracy"],
        marker="d",
        linewidth=1.0,
        label="Min Pooling",
    )
    plt.plot(
        results_df["embedding_dim"],
        results_df["self_attention_accuracy"],
        marker="o",
        linewidth=1.2,
        label="Self Attention",
    )
    plt.plot(
        results_df["embedding_dim"],
        results_df["full_attention_accuracy"],
        marker="s",
        linewidth=1.2,
        label="Full Attention",
    )
    plt.xlabel("Embedding Dimension")
    plt.ylabel("Validation Accuracy")
    plt.title("Validation Accuracy vs Embedding Dimension")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plot_path = os.path.join(output_dir, "embedding_dim_accuracy_curve.png")
    plt.savefig(plot_path, dpi=200)
    plt.close()
    print(f"Saved plot to {plot_path}")

    best_mean = results_df.loc[results_df["mean_pool_accuracy"].idxmax()]
    best_max = results_df.loc[results_df["max_pool_accuracy"].idxmax()]
    best_min = results_df.loc[results_df["min_pool_accuracy"].idxmax()]
    best_self = results_df.loc[results_df["self_attention_accuracy"].idxmax()]
    best_full = results_df.loc[results_df["full_attention_accuracy"].idxmax()]
    print(
        f"Best mean pooling: emb_dim={int(best_mean['embedding_dim'])}, "
        f"accuracy={best_mean['mean_pool_accuracy']:.4f}"
    )
    print(
        f"Best max pooling: emb_dim={int(best_max['embedding_dim'])}, "
        f"accuracy={best_max['max_pool_accuracy']:.4f}"
    )
    print(
        f"Best min pooling: emb_dim={int(best_min['embedding_dim'])}, "
        f"accuracy={best_min['min_pool_accuracy']:.4f}"
    )
    print(
        f"Best self-attention: emb_dim={int(best_self['embedding_dim'])}, "
        f"accuracy={best_self['self_attention_accuracy']:.4f}"
    )
    print(
        f"Best full-attention: emb_dim={int(best_full['embedding_dim'])}, "
        f"accuracy={best_full['full_attention_accuracy']:.4f}"
    )

    return results_df
    

#Train full attention model
hidden_dim = 256
num_epochs =5
model_full_attention = SimpleNNFullAttention(
    input_dim,
    hidden_dim,
    output_dim,
    max_position_embeddings=max_seq_len,
).to(device)
train = True
if train == True:
    print("\nTraining model with full attention")
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = create_adam_optimizer(model_full_attention.parameters(), lr=0.001)
    optimizer.zero_grad()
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
        print(f"Epoch {epoch+1}/{num_epochs}, Average Loss: {avg_loss:.4f}")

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


#Embedding dimension experiment (10 -> 500, step 10)
run_embedding_experiment = False
if run_embedding_experiment:
    embedding_dims = list(range(10, 501, 10))
    experiment_epochs = 5
    run_embedding_dimension_experiment(
        embedding_dims=embedding_dims,
        epochs=experiment_epochs,
        lr=0.001,
        output_dir="embedding_dim_experiment",
        parallel=(device_type == "cpu"),
        max_workers=2 if device_type == "cpu" else 1,
        parallel_device=device_type,
        mp_start_method="spawn",
        parallel_backend="thread",
    )