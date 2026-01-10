import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, Subset
import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold
from tqdm import tqdm
import os
from transformers import RobertaModel, RobertaTokenizer, RobertaConfig
import warnings

warnings.filterwarnings('ignore')


# Set random seed
def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True


set_seed(42)


# Dataset class
class SarcasmDataset(Dataset):
    def __init__(self, csv_file, tokenizer, max_length=200):
        """
        Args:
            csv_file: Path to CSV file
            tokenizer: RoBERTa tokenizer
            max_length: Maximum sequence length
        """
        self.data = pd.read_csv(csv_file)
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]

        # Get original text and intent text
        text = str(row['original_text'])
        intent = str(row['derived_text'])
        label = int(row['label'])

        # Encode original text
        text_encoding = self.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )

        # Encode intent text
        intent_encoding = self.tokenizer(
            intent,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )

        return {
            'text_input_ids': text_encoding['input_ids'].flatten(),
            'text_attention_mask': text_encoding['attention_mask'].flatten(),
            'intent_input_ids': intent_encoding['input_ids'].flatten(),
            'intent_attention_mask': intent_encoding['attention_mask'].flatten(),
            'label': torch.tensor(label, dtype=torch.long)
        }


# Feature projection module
class FeatureProjectionModule(nn.Module):
    def __init__(self, hidden_size):
        super(FeatureProjectionModule, self).__init__()
        self.hidden_size = hidden_size

    def forward(self, H_t, H_e):
        """
        Compute projection of H_t onto H_e
        Formula: H_t^{non} = (H_t·H_e/|H_e|) * (H_e/|H_e|)
                 H_c = H_t - H_t^{non}
        """
        # Ensure correct input dimensions
        if len(H_t.shape) == 3:  # [batch_size, seq_len, hidden_size]
            H_e_norm = torch.norm(H_e, dim=-1, keepdim=True) + 1e-8
            # Compute dot product
            dot_product = torch.sum(H_t * H_e, dim=-1, keepdim=True) / H_e_norm
            # Compute projection
            H_t_non = (dot_product * H_e) / H_e_norm
            H_c = H_t - H_t_non
        else:  # [batch_size, hidden_size]
            H_e_norm = torch.norm(H_e, dim=1, keepdim=True) + 1e-8
            # Compute dot product
            dot_product = torch.sum(H_t * H_e, dim=1, keepdim=True) / H_e_norm
            # Compute projection
            H_t_non = (dot_product * H_e) / H_e_norm
            H_c = H_t - H_t_non

        return H_c, H_t_non


# Dynamic fusion module
class DynamicFusionModule(nn.Module):
    def __init__(self, hidden_size):
        super(DynamicFusionModule, self).__init__()
        self.hidden_size = hidden_size

        # Concatenated dimension is hidden_size * 3
        self.concat_dim = hidden_size * 3

        # Weight projection layer, input dimension is concatenated dimension, output dimension is 1
        self.weight_projection = nn.Linear(self.concat_dim, 1)

    def forward(self, H_t, H_e, H_c):
        """
        Formula: H_concat = H_t ⊕ H_e ⊕ H_c
                 w = sigmoid(W·H_concat + b)
                 F = wH_t + (1-w)H_e + H_c

        Parameters:
            H_t: [batch_size, hidden_size] Original text representation
            H_e: [batch_size, hidden_size] Intent text representation
            H_c: [batch_size, hidden_size] Residual representation

        Returns:
            F: [batch_size, hidden_size] Fused features
            w: [batch_size, 1] Fusion weight
            H_concat: [batch_size, hidden_size*3] Concatenated features (optional)
        """
        # 1. Concatenate three features: H_concat = H_t ⊕ H_e ⊕ H_c
        H_concat = torch.cat([H_t, H_e, H_c], dim=-1)  # [batch_size, hidden_size*3]

        # 2. Compute fusion weight: w = sigmoid(W·H_concat + b)
        w = torch.sigmoid(self.weight_projection(H_concat))  # [batch_size, 1]

        # 3. Dynamic fusion: F = wH_t + (1-w)H_e + H_c
        F = w * H_t + (1 - w) * H_e + H_c  # [batch_size, hidden_size]

        return F, w, H_concat


# Self-attention module
class SelfAttentionModule(nn.Module):
    def __init__(self, hidden_size, num_heads=8, dropout=0.1):
        super(SelfAttentionModule, self).__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads

        assert self.head_dim * num_heads == hidden_size, "hidden_size must be divisible by num_heads"

        self.attention = nn.MultiheadAttention(hidden_size, num_heads, dropout=dropout, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(hidden_size)

    def forward(self, hidden_states):
        attended, _ = self.attention(hidden_states, hidden_states, hidden_states)
        attended = self.dropout(attended)
        attended = self.norm(hidden_states + attended)
        return attended


# Sarcasm detection model
class SarcasmDetectionModel(nn.Module):
    def __init__(self, roberta_model_name='roberta-base', num_labels=2, hidden_size=768):
        super(SarcasmDetectionModel, self).__init__()

        # Replace with RoBERTa configuration and model
        self.roberta_config = RobertaConfig.from_pretrained(roberta_model_name)
        self.text_roberta = RobertaModel.from_pretrained(roberta_model_name)
        self.intent_roberta = RobertaModel.from_pretrained(roberta_model_name)

        self.hidden_size = hidden_size  # Default hidden_size for roberta-base is also 768

        # Feature projection module
        self.feature_projection = FeatureProjectionModule(hidden_size)

        # Self-attention module (for H_t, H_e, H_c respectively)
        self.H_t_self_attention = SelfAttentionModule(hidden_size)
        self.H_e_self_attention = SelfAttentionModule(hidden_size)
        self.H_c_self_attention = SelfAttentionModule(hidden_size)

        # Dynamic fusion module
        self.dynamic_fusion = DynamicFusionModule(hidden_size)

        # Classifier
        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(hidden_size, 128),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(128, num_labels)
        )

        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        for module in [self.dynamic_fusion, self.classifier]:
            for name, param in module.named_parameters():
                if 'weight' in name and param.dim() > 1:
                    nn.init.xavier_uniform_(param)
                elif 'bias' in name:
                    nn.init.constant_(param, 0)

    def mean_pooling(self, token_embeddings, attention_mask):
        input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        sum_embeddings = torch.sum(token_embeddings * input_mask_expanded, 1)
        sum_mask = torch.clamp(input_mask_expanded.sum(1), min=1e-9)
        return sum_embeddings / sum_mask

    def forward(self, text_input_ids, text_attention_mask,
                intent_input_ids, intent_attention_mask):
        """
        Forward propagation process (according to the latest diagram and formulas):
        1. Encode text and intent to obtain H_t and H_e
        2. Obtain H_c through feature projection module
        3. H_t, H_e, H_c pass through self-attention mechanism separately
        4. Mean pooling to obtain sentence-level representations
        5. Dynamic fusion
        6. Classification
        """
        # 1. Encode original text to obtain H_t
        text_outputs = self.text_roberta(
            input_ids=text_input_ids,
            attention_mask=text_attention_mask,
            return_dict=True
        )
        H_t = text_outputs.last_hidden_state  # [batch_size, seq_len, hidden_size]

        # 1. Encode intent text to obtain H_e
        intent_outputs = self.intent_roberta(
            input_ids=intent_input_ids,
            attention_mask=intent_attention_mask,
            return_dict=True
        )
        H_e = intent_outputs.last_hidden_state  # [batch_size, seq_len, hidden_size]

        # 2. Obtain H_c through feature projection module
        # Note: Use sequence-level representations for feature projection
        H_c, H_t_non = self.feature_projection(H_t, H_e)  # H_c = H_t - projection(H_t on H_e)

        # 3. H_t, H_e, H_c pass through self-attention mechanism separately
        # Formula: H_t = Self_Attention(H_t)
        H_t_att = self.H_t_self_attention(H_t)

        # Formula: H_e = Self_Attention(H_e)
        H_e_att = self.H_e_self_attention(H_e)

        # Formula: H_c = Self_Attention(H_c)
        H_c_att = self.H_c_self_attention(H_c)

        # 4. Mean pooling to obtain sentence-level representations
        # Use mean pooling to convert sequence-level representations to sentence-level representations
        H_t_sent = self.mean_pooling(H_t_att, text_attention_mask)  # [batch_size, hidden_size]
        H_e_sent = self.mean_pooling(H_e_att, intent_attention_mask)  # [batch_size, hidden_size]
        H_c_sent = self.mean_pooling(H_c_att, text_attention_mask)  # [batch_size, hidden_size]
        # Note: H_c uses text_attention_mask because H_c is obtained from projection of H_t

        # 5. Dynamic fusion
        # Modified formula: H_concat = H_t ⊕ H_e ⊕ H_c
        #                  w = sigmoid(W·H_concat + b)
        #                  F = wH_t + (1-w)H_e + H_c
        F, fusion_weight, H_concat = self.dynamic_fusion(H_t_sent, H_e_sent, H_c_sent)

        # 6. Classification
        logits = self.classifier(F)

        return logits, fusion_weight


# Training function (single epoch)
def train_epoch(model, dataloader, criterion, optimizer, device, scheduler=None):
    model.train()
    total_loss = 0
    all_preds = []
    all_labels = []

    progress_bar = tqdm(dataloader, desc='Training')
    for batch in progress_bar:
        # Move data to device
        text_input_ids = batch['text_input_ids'].to(device)
        text_attention_mask = batch['text_attention_mask'].to(device)
        intent_input_ids = batch['intent_input_ids'].to(device)
        intent_attention_mask = batch['intent_attention_mask'].to(device)
        labels = batch['label'].to(device)

        # Forward propagation
        optimizer.zero_grad()
        logits, _ = model(text_input_ids, text_attention_mask,
                          intent_input_ids, intent_attention_mask)
        loss = criterion(logits, labels)

        # Backward propagation
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        if scheduler:
            scheduler.step()

        # Compute metrics
        total_loss += loss.item()
        preds = torch.argmax(logits, dim=-1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

        # Update progress bar
        progress_bar.set_postfix({'loss': loss.item()})

    avg_loss = total_loss / len(dataloader)
    accuracy = accuracy_score(all_labels, all_preds)
    precision = precision_score(all_labels, all_preds, average='binary')
    recall = recall_score(all_labels, all_preds, average='binary')
    f1 = f1_score(all_labels, all_preds, average='binary')

    return avg_loss, accuracy, precision, recall, f1


# Validation function
def validate_epoch(model, dataloader, criterion, device):
    model.eval()
    total_loss = 0
    all_preds = []
    all_labels = []
    all_fusion_weights = []

    with torch.no_grad():
        progress_bar = tqdm(dataloader, desc='Validation')
        for batch in progress_bar:
            text_input_ids = batch['text_input_ids'].to(device)
            text_attention_mask = batch['text_attention_mask'].to(device)
            intent_input_ids = batch['intent_input_ids'].to(device)
            intent_attention_mask = batch['intent_attention_mask'].to(device)
            labels = batch['label'].to(device)

            logits, fusion_weights = model(text_input_ids, text_attention_mask,
                                           intent_input_ids, intent_attention_mask)
            loss = criterion(logits, labels)

            total_loss += loss.item()
            preds = torch.argmax(logits, dim=-1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_fusion_weights.extend(fusion_weights.cpu().numpy())

            progress_bar.set_postfix({'loss': loss.item()})

    avg_loss = total_loss / len(dataloader)
    accuracy = accuracy_score(all_labels, all_preds)
    precision = precision_score(all_labels, all_preds, average='binary')
    recall = recall_score(all_labels, all_preds, average='binary')
    f1 = f1_score(all_labels, all_preds, average='binary')
    conf_matrix = confusion_matrix(all_labels, all_preds)

    return avg_loss, accuracy, precision, recall, f1, conf_matrix, all_fusion_weights


# Test function
def test_model(model, dataloader, device):
    model.eval()
    all_preds = []
    all_labels = []
    all_probs = []
    all_fusion_weights = []

    with torch.no_grad():
        for batch in tqdm(dataloader, desc='Testing'):
            text_input_ids = batch['text_input_ids'].to(device)
            text_attention_mask = batch['text_attention_mask'].to(device)
            intent_input_ids = batch['intent_input_ids'].to(device)
            intent_attention_mask = batch['intent_attention_mask'].to(device)
            labels = batch['label'].to(device)

            logits, fusion_weights = model(text_input_ids, text_attention_mask,
                                           intent_input_ids, intent_attention_mask)

            probs = torch.softmax(logits, dim=-1)
            preds = torch.argmax(logits, dim=-1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
            all_fusion_weights.extend(fusion_weights.cpu().numpy())

    # Compute various metrics
    accuracy = accuracy_score(all_labels, all_preds)
    precision = precision_score(all_labels, all_preds, average='binary')
    recall = recall_score(all_labels, all_preds, average='binary')
    f1 = f1_score(all_labels, all_preds, average='binary')
    conf_matrix = confusion_matrix(all_labels, all_preds)

    return {
        'predictions': all_preds,
        'labels': all_labels,
        'probabilities': all_probs,
        'fusion_weights': all_fusion_weights,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'confusion_matrix': conf_matrix
    }


# Train single fold model
def train_fold(model, train_loader, val_loader, criterion, optimizer, scheduler, device, epochs, fold_idx):
    """Train model for a single fold and return best results"""
    best_val_f1 = 0
    best_model_state = None
    fold_history = {
        'train_loss': [], 'train_acc': [], 'train_f1': [],
        'val_loss': [], 'val_acc': [], 'val_f1': []
    }

    print(f"\n=== Fold {fold_idx + 1} Training ===")
    for epoch in range(epochs):
        print(f"\nEpoch {epoch + 1}/{epochs}")
        print("-" * 30)

        # Training
        train_loss, train_acc, train_prec, train_rec, train_f1 = train_epoch(
            model, train_loader, criterion, optimizer, device, scheduler
        )

        # Validation
        val_loss, val_acc, val_prec, val_rec, val_f1, val_conf, _ = validate_epoch(
            model, val_loader, criterion, device
        )

        # Record history
        fold_history['train_loss'].append(train_loss)
        fold_history['train_acc'].append(train_acc)
        fold_history['train_f1'].append(train_f1)
        fold_history['val_loss'].append(val_loss)
        fold_history['val_acc'].append(val_acc)
        fold_history['val_f1'].append(val_f1)

        # Print results
        print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}, Train F1: {train_f1:.4f}")
        print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}, Val F1: {val_f1:.4f}")

        # Save best model for this fold
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_model_state = model.state_dict().copy()
            print(f"Fold {fold_idx + 1} New best model! Val F1: {val_f1:.4f}")

    # Load best model for this fold
    model.load_state_dict(best_model_state)

    # Evaluate best model on validation set
    val_loss, val_acc, val_prec, val_rec, val_f1, val_conf, _ = validate_epoch(
        model, val_loader, criterion, device
    )

    fold_results = {
        'best_val_f1': best_val_f1,
        'val_accuracy': val_acc,
        'val_precision': val_prec,
        'val_recall': val_rec,
        'val_confusion_matrix': val_conf,
        'history': fold_history
    }

    return model, fold_results


# Main cross validation function
def cross_validation_main(train_csv, test_csv, n_splits=5, epochs=10, batch_size=16, lr=1e-5):
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    print(f"\n=== Starting {n_splits}-Fold Cross Validation ===")

    # Initialize RoBERTa tokenizer
    tokenizer = RobertaTokenizer.from_pretrained('roberta-base')

    # Create full datasets
    full_train_dataset = SarcasmDataset(train_csv, tokenizer)
    test_dataset = SarcasmDataset(test_csv, tokenizer)

    # Get labels for stratified split
    labels = full_train_dataset.data['label'].values

    # Initialize stratified K-fold (preserve label distribution)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    # Store results for all folds
    cv_results = {
        'fold_results': [],
        'avg_accuracy': 0,
        'avg_precision': 0,
        'avg_recall': 0,
        'avg_f1': 0,
        'all_confusion_matrices': []
    }

    # Cross validation loop
    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(range(len(full_train_dataset)), labels)):
        # Create fold datasets
        train_dataset = Subset(full_train_dataset, train_idx)
        val_dataset = Subset(full_train_dataset, val_idx)

        # Create data loaders
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=2)

        # Initialize new model for each fold (avoid weight leakage)
        model = SarcasmDetectionModel(num_labels=2)
        model.to(device)

        # Define loss function and optimizer
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

        # Learning rate scheduler
        total_steps = len(train_loader) * epochs
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps)

        # Train fold
        model, fold_result = train_fold(
            model, train_loader, val_loader, criterion, optimizer, scheduler,
            device, epochs, fold_idx
        )

        # Save fold results
        cv_results['fold_results'].append(fold_result)
        cv_results['all_confusion_matrices'].append(fold_result['val_confusion_matrix'])

        # Save fold model
        torch.save({
            'fold_idx': fold_idx,
            'model_state_dict': model.state_dict(),
            'fold_results': fold_result
        }, f'sarcasm_roberta_fold_{fold_idx + 1}.pth')

        print(f"\nFold {fold_idx + 1} completed. Best Val F1: {fold_result['best_val_f1']:.4f}")

    # Calculate average metrics across all folds
    accuracies = [f['val_accuracy'] for f in cv_results['fold_results']]
    precisions = [f['val_precision'] for f in cv_results['fold_results']]
    recalls = [f['val_recall'] for f in cv_results['fold_results']]
    f1_scores = [f['best_val_f1'] for f in cv_results['fold_results']]

    cv_results['avg_accuracy'] = np.mean(accuracies)
    cv_results['avg_precision'] = np.mean(precisions)
    cv_results['avg_recall'] = np.mean(recalls)
    cv_results['avg_f1'] = np.mean(f1_scores)

    # Print cross validation summary
    print("\n" + "=" * 60)
    print(f"{n_splits}-Fold Cross Validation Summary")
    print("=" * 60)
    print(f"Average Accuracy:  {cv_results['avg_accuracy']:.4f} (±{np.std(accuracies):.4f})")
    print(f"Average Precision: {cv_results['avg_precision']:.4f} (±{np.std(precisions):.4f})")
    print(f"Average Recall:    {cv_results['avg_recall']:.4f} (±{np.std(recalls):.4f})")
    print(f"Average F1-Score:  {cv_results['avg_f1']:.4f} (±{np.std(f1_scores):.4f})")

    # Train final model on full training data
    print("\n" + "=" * 60)
    print("Training final model on full training data")
    print("=" * 60)

    # Initialize final model
    final_model = SarcasmDetectionModel(num_labels=2)
    final_model.to(device)

    # Create full train loader
    full_train_loader = DataLoader(full_train_dataset, batch_size=batch_size, shuffle=True, num_workers=2)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=2)

    # Final model training
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(final_model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = len(full_train_loader) * epochs
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps)

    best_final_f1 = 0
    final_history = {
        'train_loss': [], 'train_acc': [], 'train_f1': []
    }

    for epoch in range(epochs):
        print(f"\nFinal Model Epoch {epoch + 1}/{epochs}")
        print("-" * 30)

        train_loss, train_acc, train_prec, train_rec, train_f1 = train_epoch(
            final_model, full_train_loader, criterion, optimizer, device, scheduler
        )

        final_history['train_loss'].append(train_loss)
        final_history['train_acc'].append(train_acc)
        final_history['train_f1'].append(train_f1)

        print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}, Train F1: {train_f1:.4f}")

        if train_f1 > best_final_f1:
            best_final_f1 = train_f1
            best_final_state = final_model.state_dict().copy()

    # Load best final model
    final_model.load_state_dict(best_final_state)

    # Evaluate on test set
    print("\n" + "=" * 60)
    print("Evaluating final model on test set")
    print("=" * 60)

    test_results = test_model(final_model, test_loader, device)

    # Print test results
    print("\nFinal Model Test Results:")
    print(f"Accuracy:  {test_results['accuracy']:.4f}")
    print(f"Precision: {test_results['precision']:.4f}")
    print(f"Recall:    {test_results['recall']:.4f}")
    print(f"F1-Score:  {test_results['f1_score']:.4f}")
    print(f"\nConfusion Matrix:")
    print(test_results['confusion_matrix'])

    # Save final model and all results
    torch.save({
        'cv_results': cv_results,
        'final_model_state_dict': final_model.state_dict(),
        'final_history': final_history,
        'test_results': test_results
    }, 'sarcasm_detection_roberta_cv_final.pth')

    # Save detailed test predictions
    results_df = pd.DataFrame({
        'true_labels': test_results['labels'],
        'predicted_labels': test_results['predictions'],
        'sarcasm_probability': [p[1] for p in test_results['probabilities']],
        'fusion_weight': [w[0] for w in test_results['fusion_weights']]
    })
    results_df.to_csv('roberta_cv_test_predictions.csv', index=False)

    # Save CV summary
    cv_summary_df = pd.DataFrame({
        'Fold': [f'Fold {i + 1}' for i in range(n_splits)] + ['Average', 'Std'],
        'Accuracy': accuracies + [cv_results['avg_accuracy'], np.std(accuracies)],
        'Precision': precisions + [cv_results['avg_precision'], np.std(precisions)],
        'Recall': recalls + [cv_results['avg_recall'], np.std(recalls)],
        'F1-Score': f1_scores + [cv_results['avg_f1'], np.std(f1_scores)]
    })
    cv_summary_df.to_csv('roberta_cv_summary.csv', index=False)

    print("\n=== All Results Saved ===")
    print("1. Cross validation summary: roberta_cv_summary.csv")
    print("2. Test predictions: roberta_cv_test_predictions.csv")
    print("3. Final model and results: sarcasm_detection_roberta_cv_final.pth")
    print(f"4. Fold models: sarcasm_roberta_fold_1~{n_splits}.pth")

    return final_model, cv_results, test_results


# Example usage
if __name__ == "__main__":
    # Data paths
    train_csv = "train_data.csv"
    test_csv = "test_data.csv"

    # Run cross validation
    try:
        final_model, cv_results, test_results = cross_validation_main(
            train_csv=train_csv,
            test_csv=test_csv,
            n_splits=5,  # 5-fold cross validation
            epochs=10,  # Training epochs per fold
            batch_size=16,
            lr=1e-5
        )
    except Exception as e:
        print(f"Error during execution: {e}")
        import traceback

        traceback.print_exc()
