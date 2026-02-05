import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, Subset
import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold
from tqdm import tqdm
from transformers import RobertaModel, RobertaTokenizer, RobertaConfig
import warnings

warnings.filterwarnings('ignore')


# Set random seed
def set_seed(seed=666):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True


set_seed(666)


# Dataset class
class SarcasmDataset(Dataset):
    def __init__(self, csv_file, tokenizer, max_length=128):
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


# Self-attention module with independent K, Q, V projections
class SelfAttentionModule(nn.Module):
    def __init__(self, hidden_size, num_heads=8, dropout=0.1):
        super(SelfAttentionModule, self).__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads

        assert self.head_dim * num_heads == hidden_size, "hidden_size must be divisible by num_heads"

        # Independent projections for K, Q, V
        self.W_k = nn.Linear(hidden_size, hidden_size)
        self.W_q = nn.Linear(hidden_size, hidden_size)
        self.W_v = nn.Linear(hidden_size, hidden_size)

        self.attention_dropout = nn.Dropout(dropout)
        self.output_dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(hidden_size)

    def forward(self, x):
        """
        Self-attention with independent K, Q, V projections
        Formula: Attention(Q, K, V) = softmax(Q·K^T/√d_k) · V
        """
        batch_size, seq_len, hidden_size = x.shape

        # Project to K, Q, V
        K = self.W_k(x).reshape(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        Q = self.W_q(x).reshape(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.W_v(x).reshape(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        # Compute attention scores
        attention_scores = torch.matmul(Q, K.transpose(-2, -1)) / torch.sqrt(
            torch.tensor(self.head_dim, dtype=torch.float32, device=x.device))
        attention_probs = torch.softmax(attention_scores, dim=-1)
        attention_probs = self.attention_dropout(attention_probs)

        # Apply attention to V
        context = torch.matmul(attention_probs, V)
        context = context.transpose(1, 2).reshape(batch_size, seq_len, hidden_size)

        # Residual connection and layer norm
        output = self.output_dropout(context)
        output = self.norm(x + output)

        return output, attention_probs


# Cross-modal attention module (based on diagram: KQV interaction)
class CrossModalAttentionModule(nn.Module):
    def __init__(self, hidden_size, num_heads=8, dropout=0.1):
        super(CrossModalAttentionModule, self).__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads

        assert self.head_dim * num_heads == hidden_size, "hidden_size must be divisible by num_heads"

        # Projections for cross-modal attention
        self.W_k_text = nn.Linear(hidden_size, hidden_size)
        self.W_q_intent = nn.Linear(hidden_size, hidden_size)
        self.W_v_text = nn.Linear(hidden_size, hidden_size)

        self.attention_dropout = nn.Dropout(dropout)
        self.output_dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(hidden_size)

    def forward(self, text_features, intent_features):
        """
        Cross-modal attention: K from text, Q from intent, V from text
        Formula: H_t = Attention(Q_intent, K_text, V_text)
        """
        batch_size, seq_len, hidden_size = text_features.shape

        # Get K from text, Q from intent, V from text
        K = self.W_k_text(text_features).reshape(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        Q = self.W_q_intent(intent_features).reshape(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.W_v_text(text_features).reshape(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        # Compute attention scores
        attention_scores = torch.matmul(Q, K.transpose(-2, -1)) / torch.sqrt(
            torch.tensor(self.head_dim, dtype=torch.float32, device=text_features.device))
        attention_probs = torch.softmax(attention_scores, dim=-1)
        attention_probs = self.attention_dropout(attention_probs)

        # Apply attention to V
        context = torch.matmul(attention_probs, V)
        context = context.transpose(1, 2).reshape(batch_size, seq_len, hidden_size)

        # Residual connection and layer norm
        output = self.output_dropout(context)
        output = self.norm(text_features + output)

        return output, attention_probs


# Feature projection module (based on diagram)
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


# Dynamic fusion module with three independent weights that sum to 1
class DynamicFusionModule(nn.Module):
    def __init__(self, hidden_size):
        super(DynamicFusionModule, self).__init__()
        self.hidden_size = hidden_size

        # Concatenated dimension is hidden_size * 3
        self.concat_dim = hidden_size * 3

        # Weight projection layer for three weights
        self.weight_projection = nn.Sequential(
            nn.Linear(self.concat_dim, 128),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(128, 3)  # Output 3 weights for a, b, c
        )

    def forward(self, H_t, H_e, H_c):
        """
        Formula: H_concat = H_t ⊕ H_e ⊕ H_c
                 [a, b, c] = softmax(W·H_concat + b)
                 H_mix = a*H_t + b*H_e + c*H_c
                 where a + b + c = 1 (enforced by softmax)
        """
        # 1. Concatenate three features
        H_concat = torch.cat([H_t, H_e, H_c], dim=-1)  # [batch_size, hidden_size*3]

        # 2. Compute three fusion weights using softmax
        raw_weights = self.weight_projection(H_concat)  # [batch_size, 3]
        weights = torch.softmax(raw_weights, dim=-1)  # [batch_size, 3], a+b+c=1

        # Split weights
        a = weights[:, 0].unsqueeze(-1)  # [batch_size, 1]
        b = weights[:, 1].unsqueeze(-1)  # [batch_size, 1]
        c = weights[:, 2].unsqueeze(-1)  # [batch_size, 1]

        # 3. Dynamic fusion: H_mix = a*H_t + b*H_e + c*H_c
        H_mix = a * H_t + b * H_e + c * H_c  # [batch_size, hidden_size]

        return H_mix, weights, H_concat


# Sarcasm detection model (updated architecture)
class SarcasmDetectionModel(nn.Module):
    def __init__(self, roberta_model_name='roberta-base', num_labels=2, hidden_size=768):
        super(SarcasmDetectionModel, self).__init__()

        # Replace with RoBERTa configuration and model
        self.roberta_config = RobertaConfig.from_pretrained(roberta_model_name)
        self.text_roberta = RobertaModel.from_pretrained(roberta_model_name)
        self.intent_roberta = RobertaModel.from_pretrained(roberta_model_name)

        self.hidden_size = hidden_size

        # Independent self-attention modules for text and intent
        self.text_self_attention = SelfAttentionModule(hidden_size)
        self.intent_self_attention = SelfAttentionModule(hidden_size)

        # Cross-modal attention modules (KQV interaction as per diagram)
        # H_t: K from text, Q from intent, V from text
        # H_e: K from intent, Q from text, V from intent
        self.cross_attention_H_t = CrossModalAttentionModule(hidden_size)
        self.cross_attention_H_e = CrossModalAttentionModule(hidden_size)

        # Feature projection module
        self.feature_projection = FeatureProjectionModule(hidden_size)

        # Dynamic fusion module
        self.dynamic_fusion = DynamicFusionModule(hidden_size)

        # Conflict-aware module (additional layer for H_c)
        self.conflict_module = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.LayerNorm(hidden_size)
        )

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
        for module in [self.cross_attention_H_t, self.cross_attention_H_e,
                       self.dynamic_fusion, self.conflict_module, self.classifier]:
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
        Forward propagation according to the diagram:
        1. Encode text and intent with RoBERTa
        2. Apply independent self-attention to get K, Q, V
        3. Cross-modal attention to get H_t and H_e
        4. Feature projection to get H_c
        5. Apply conflict-aware module to H_c
        6. Mean pooling to sentence level
        7. Dynamic fusion: H_mix = a*H_t + b*H_e + c*H_c
        8. Classification
        """
        # 1. Encode original text and intent text
        text_outputs = self.text_roberta(
            input_ids=text_input_ids,
            attention_mask=text_attention_mask,
            return_dict=True
        )
        text_features = text_outputs.last_hidden_state  # [batch_size, seq_len, hidden_size]

        intent_outputs = self.intent_roberta(
            input_ids=intent_input_ids,
            attention_mask=intent_attention_mask,
            return_dict=True
        )
        intent_features = intent_outputs.last_hidden_state  # [batch_size, seq_len, hidden_size]

        # 2. Apply independent self-attention
        text_self_att, text_att_probs = self.text_self_attention(text_features)
        intent_self_att, intent_att_probs = self.intent_self_attention(intent_features)

        # 3. Cross-modal attention (KQV interaction as per diagram)
        # H_t: K from text, Q from intent, V from text
        H_t, cross_att_probs_t = self.cross_attention_H_t(text_self_att, intent_self_att)

        # H_e: K from intent, Q from text, V from intent
        # We need to swap the roles for H_e
        H_e, cross_att_probs_e = self.cross_attention_H_e(intent_self_att, text_self_att)

        # 4. Feature projection to get H_c
        H_c, H_t_non = self.feature_projection(H_t, H_e)  # H_c = H_t - projection(H_t on H_e)

        # 5. Apply conflict-aware module to H_c
        H_c_conflict = self.conflict_module(H_c)

        # 6. Mean pooling to get sentence-level representations
        H_t_sent = self.mean_pooling(H_t, text_attention_mask)  # [batch_size, hidden_size]
        H_e_sent = self.mean_pooling(H_e, intent_attention_mask)  # [batch_size, hidden_size]
        H_c_sent = self.mean_pooling(H_c_conflict, text_attention_mask)  # [batch_size, hidden_size]

        # 7. Dynamic fusion: H_mix = a*H_t + b*H_e + c*H_c
        H_mix, fusion_weights, H_concat = self.dynamic_fusion(H_t_sent, H_e_sent, H_c_sent)

        # 8. Classification
        logits = self.classifier(H_mix)

        # Return attention probabilities for analysis
        attention_info = {
            'text_self_attention': text_att_probs,
            'intent_self_attention': intent_att_probs,
            'cross_attention_H_t': cross_att_probs_t,
            'cross_attention_H_e': cross_att_probs_e
        }

        return logits, fusion_weights, attention_info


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
        logits, _, _ = model(text_input_ids, text_attention_mask,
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

            logits, fusion_weights, _ = model(text_input_ids, text_attention_mask,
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

            logits, fusion_weights, _ = model(text_input_ids, text_attention_mask,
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

    # Print average fusion weights for analysis
    avg_weights = np.mean(test_results['fusion_weights'], axis=0)
    print(f"\nAverage Fusion Weights (a, b, c):")
    print(f"  a (H_t weight): {avg_weights[0]:.4f}")
    print(f"  b (H_e weight): {avg_weights[1]:.4f}")
    print(f"  c (H_c weight): {avg_weights[2]:.4f}")
    print(f"  Sum: {np.sum(avg_weights):.4f}")

    # Save final model and all results
    torch.save({
        'cv_results': cv_results,
        'final_model_state_dict': final_model.state_dict(),
        'final_history': final_history,
        'test_results': test_results
    }, 'sarcasm_detection_roberta_cv_final.pth')

    # Save detailed test predictions with all three weights
    results_df = pd.DataFrame({
        'true_labels': test_results['labels'],
        'predicted_labels': test_results['predictions'],
        'sarcasm_probability': [p[1] for p in test_results['probabilities']],
        'weight_a': [w[0] for w in test_results['fusion_weights']],
        'weight_b': [w[1] for w in test_results['fusion_weights']],
        'weight_c': [w[2] for w in test_results['fusion_weights']]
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