import random

import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from data_trf import load_imdb


def set_seed(seed: int) -> None:
	random.seed(seed)
	torch.manual_seed(seed)
	if torch.cuda.is_available():
		torch.cuda.manual_seed_all(seed)


def ids_to_text(token_ids, i2w):
	skip_tokens = {".pad", ".start", ".end"}
	words = []
	vocab_size = len(i2w)
	for token_id in token_ids:
		token_id = int(token_id)
		if token_id < 0 or token_id >= vocab_size:
			continue
		word = str(i2w[token_id])
		if word in skip_tokens:
			continue
		words.append(word)
	return " ".join(words)


class ImdbBertDataset(Dataset):
	def __init__(self, texts, labels, tokenizer, max_length: int):
		self.labels = labels
		self.encodings = tokenizer(
			texts,
			truncation=True,
			padding=True,
			max_length=max_length,
			return_tensors="pt",
		)

	def __len__(self):
		return len(self.labels)

	def __getitem__(self, idx):
		item = {key: value[idx] for key, value in self.encodings.items()}
		item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
		return item


def evaluate(model, dataloader, device):
	model.eval()
	total_loss = 0.0
	total_correct = 0
	total = 0
	with torch.no_grad():
		for batch in dataloader:
			batch = {k: v.to(device) for k, v in batch.items()}
			outputs = model(**batch)
			total_loss += outputs.loss.item()
			predictions = outputs.logits.argmax(dim=-1)
			total_correct += (predictions == batch["labels"]).sum().item()
			total += batch["labels"].size(0)
	avg_loss = total_loss / len(dataloader)
	accuracy = total_correct / total
	return avg_loss, accuracy


def main():
	model_name = "bert-base-uncased"
	epochs = 2
	batch_size = 8
	lr = 2e-5
	max_length = 256
	seed = 42
	final = False
	save_dir = "bert_imdb_finetuned"

	set_seed(seed)

	print("Loading IMDB dataset from data_trf.load_imdb...")
	(x_train, y_train), (x_eval, y_eval), (i2w, _), num_labels = load_imdb(final=final)

	print("Converting token IDs back to text...")
	train_texts = [ids_to_text(seq, i2w) for seq in x_train]
	eval_texts = [ids_to_text(seq, i2w) for seq in x_eval]

	print(f"Train size: {len(train_texts)} | Eval size: {len(eval_texts)}")
	print(f"Downloading tokenizer and model: {model_name}")
	tokenizer = AutoTokenizer.from_pretrained(model_name)
	model = AutoModelForSequenceClassification.from_pretrained(
		model_name,
		num_labels=num_labels,
	)

	train_dataset = ImdbBertDataset(train_texts, y_train, tokenizer, max_length)
	eval_dataset = ImdbBertDataset(eval_texts, y_eval, tokenizer, max_length)

	train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
	eval_loader = DataLoader(eval_dataset, batch_size=batch_size)

	device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
	model.to(device)
	optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

	print(f"Training on device: {device}")
	for epoch in range(epochs):
		model.train()
		running_loss = 0.0
		for batch in train_loader:
			batch = {k: v.to(device) for k, v in batch.items()}
			optimizer.zero_grad()
			outputs = model(**batch)
			loss = outputs.loss
			loss.backward()
			optimizer.step()
			running_loss += loss.item()

		train_loss = running_loss / len(train_loader)
		eval_loss, eval_acc = evaluate(model, eval_loader, device)
		print(
			f"Epoch {epoch + 1}/{epochs} | "
			f"Train Loss: {train_loss:.4f} | Eval Loss: {eval_loss:.4f} | Eval Acc: {eval_acc:.4f}"
		)

	print(f"Saving fine-tuned model and tokenizer to: {save_dir}")
	model.save_pretrained(save_dir)
	tokenizer.save_pretrained(save_dir)
	print("Done.")


if __name__ == "__main__":
	main()



