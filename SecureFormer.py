# PyTorch Tool
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset

# Huggingface tool
from transformers import PreTrainedTokenizerFast
from tokenizers.implementations import ByteLevelBPETokenizer

# Utility Functions
import os
from dataclasses import dataclass
from typing import Optional


# ============================================================================
# CONFIG CLASS
# ============================================================================
@dataclass
class SecureFormerConfig:
    """Configuration class for SecureFormer model"""
    vocab_size: int = 5000
    embed_dim: int = 128
    num_encoder_blocks: int = 1
    num_attention_heads: int = 4
    hidden_dropout_prob: float = 0.1
    attention_probs_dropout_prob: float = 0.1
    max_position_embeddings: int = 512
    layer_norm_eps: float = 1e-12
    num_classes: int = 0
    
    def __post_init__(self):
        assert self.embed_dim % self.num_attention_heads == 0, \
            f"embed_dim must be divisible by num_attention_heads"
        assert self.num_classes > 0, "num_classes must be specified for classification tasks"


# ============================================================================
# HELPER FUNCTIONS
# ============================================================================
def train_tokenizer(text, vocab_size=5000, max_token_length=512, save_path="./tokenizer"):
    """Train a BPE tokenizer and save in HuggingFace format"""
    core_special_tokens = {
        "bos_token": "<s>",
        "eos_token": "</s>",
        "unk_token": "<unk>",
        "pad_token": "<pad>",
        "mask_token": "<mask>",
        "cls_token": "[CLS]",
        "sep_token": "</s>"
    }
    additional_tokens = ["[VAL]", "[NULL]"]
    
    byte_level_tokenizer = ByteLevelBPETokenizer()
    byte_level_tokenizer.train_from_iterator(
        text,
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=list(core_special_tokens.values()) + additional_tokens
    )

    hf_tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=byte_level_tokenizer,
        **core_special_tokens,  # Dynamically unpacks
        additional_special_tokens=additional_tokens,
        model_max_length=max_token_length
    )

    os.makedirs(save_path, exist_ok=True)
    hf_tokenizer.save_pretrained(save_path)
    return hf_tokenizer


def col_encode(row, columns):
    """Combine column name with its value for each row"""
    if not columns or len(row) != len(columns):
        raise ValueError(f"Row length must match columns length")
    
    # Add [VAL] token between column name and value
    encoded = [f"{col} [VAL] {str(val).strip()}" for col, val in zip(columns, row)]
    encoded = " ".join(encoded)    
    return "[CLS] " + encoded + " </s>" # add special Classification and EOS tokens

def prepare_data_for_llm(df, non_feature_cols=None, save_data=False):
    """Prepare data by combining features into single column"""
    if df is None or df.empty:
        raise ValueError("DataFrame cannot be None or empty")
    
    if non_feature_cols is None:
        non_feature_cols = ["ip.src_host", "ip.dst_host"]

    #  Standardised null values as [NULL] special token
    # null_targets = ["", "0.0", "0", 0, 0.0, None]
    null_targets = [None] # or just ignore this step and let it default to nan
    df = df.replace(null_targets, "[NULL]")

    if any(col in df.columns for col in non_feature_cols):
        feature_col = [col for col in df.columns if col not in non_feature_cols]
        non_feature_cols = [col for col in non_feature_cols if col in df.columns]
        df = df[non_feature_cols + feature_col]
        
        num_non_feature = len(non_feature_cols)
        df['features'] = df.iloc[:, num_non_feature:].apply(
            lambda row: col_encode(row.values, feature_col), axis=1
        )
        df = df[non_feature_cols + ['features']]
    else:
        df['features'] = df.apply(
            lambda row: col_encode(row.values, df.columns.tolist()), axis=1
        )

    if save_data:
        df.to_json("encoded.jsonl", orient="records", lines=True)

    return df


class TextDataset(Dataset):
    """PyTorch Dataset for tokenized text with labels"""
    def __init__(self, encoding, labels):
        self.input_ids = encoding['input_ids']
        self.attention_mask = encoding['attention_mask']
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return {
            'input_ids': self.input_ids[idx],
            'attention_mask': self.attention_mask[idx],
            'labels': self.labels[idx]
        }

# ============================================================================
# EMBEDDING LAYER
# ============================================================================
class Embeddings(nn.Module):
    """Token + Position embeddings with LayerNorm and dropout"""
    
    def __init__(self, config: SecureFormerConfig):
        super().__init__()
        self.token_embeddings = nn.Embedding(config.vocab_size, config.embed_dim)
        self.position_embeddings = nn.Embedding(config.max_position_embeddings, config.embed_dim)
        self.LayerNorm = nn.LayerNorm(config.embed_dim, eps=config.layer_norm_eps)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        seq_length = input_ids.size(1)
        position_ids = torch.arange(seq_length, dtype=torch.long, device=input_ids.device)
        position_ids = position_ids.unsqueeze(0).expand_as(input_ids)

        token_embeds = self.token_embeddings(input_ids)
        position_embeds = self.position_embeddings(position_ids)

        embeddings = token_embeds + position_embeds
        embeddings = self.LayerNorm(embeddings)
        embeddings = self.dropout(embeddings)
        return embeddings


# ============================================================================
# ENCODER SUBLAYER 1: MULTI-HEAD ATTENTION + RESIDUAL + LAYER NORM
# ============================================================================
class MultiHeadAttentionSublayer(nn.Module):
    """Multi-head self-attention with residual connection and layer normalization"""
    
    def __init__(self, config: SecureFormerConfig):
        super().__init__()
        self.num_attention_heads = config.num_attention_heads
        self.attention_head_size = config.embed_dim // config.num_attention_heads
        self.all_head_size = self.num_attention_heads * self.attention_head_size

        self.query = nn.Linear(config.embed_dim, self.all_head_size)
        self.key = nn.Linear(config.embed_dim, self.all_head_size)
        self.value = nn.Linear(config.embed_dim, self.all_head_size)
        self.output_dense = nn.Linear(config.embed_dim, config.embed_dim)
        
        self.attention_dropout = nn.Dropout(config.attention_probs_dropout_prob)
        self.output_dropout = nn.Dropout(config.hidden_dropout_prob)
        self.LayerNorm = nn.LayerNorm(config.embed_dim, eps=config.layer_norm_eps)

    def transpose_for_scores(self, x: torch.Tensor, batch_size: int) -> torch.Tensor:
        x = x.view(batch_size, -1, self.num_attention_heads, self.attention_head_size)
        return x.permute(0, 2, 1, 3)

    def forward(self, hidden_states: torch.Tensor, attention_mask=None) -> torch.Tensor:
        batch_size, seq_len, _ = hidden_states.size()

        query_layer = self.transpose_for_scores(self.query(hidden_states), batch_size)
        key_layer = self.transpose_for_scores(self.key(hidden_states), batch_size)
        value_layer = self.transpose_for_scores(self.value(hidden_states), batch_size)

        attention_scores = torch.matmul(query_layer, key_layer.transpose(-1, -2))
        attention_scores = attention_scores / (self.attention_head_size ** 0.5)
        
        # Apply attention mask BEFORE softmax
        if attention_mask is not None:
            # Reshape mask for broadcasting: (batch, 1, 1, seq_len)
            attention_mask = attention_mask.unsqueeze(1).unsqueeze(1)
            attention_scores = attention_scores.masked_fill(attention_mask == 0, float('-inf'))

        attention_probs = F.softmax(attention_scores, dim=-1)
        attention_probs = self.attention_dropout(attention_probs)

        context_layer = torch.matmul(attention_probs, value_layer)
        context_layer = context_layer.permute(0, 2, 1, 3).contiguous()
        context_layer = context_layer.view(batch_size, seq_len, self.all_head_size)

        attention_output = self.output_dense(context_layer)
        attention_output = self.output_dropout(attention_output)
        
        # Residual connection + Layer normalization
        attention_output = self.LayerNorm(attention_output + hidden_states)
        return attention_output


# ============================================================================
# ENCODER SUBLAYER 2: FEED-FORWARD + RESIDUAL + LAYER NORM
# ============================================================================
class FeedForwardSublayer(nn.Module):
    """Feed-forward network with residual connection and layer normalisation"""
    
    def __init__(self, config: SecureFormerConfig):
        super().__init__()
        self.dense1 = nn.Linear(config.embed_dim, config.embed_dim * 4)
        self.dense2 = nn.Linear(config.embed_dim * 4, config.embed_dim)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        self.LayerNorm = nn.LayerNorm(config.embed_dim, eps=config.layer_norm_eps)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_tensor = hidden_states
        
        hidden_states = self.dense1(hidden_states)
        hidden_states = self.activation(hidden_states)
        hidden_states = self.dense2(hidden_states)
        hidden_states = self.dropout(hidden_states)
        
        # Residual connection + Layer normalization
        hidden_states = self.LayerNorm(hidden_states + input_tensor)
        return hidden_states


# ============================================================================
# ENCODER LAYER: Combines 2 Sublayers (PROPER TRANSFORMER PATTERN)
# ============================================================================
class EncoderBlock(nn.Module):
    """Single transformer encoder layer: Attention Sublayer + Feed-Forward Sublayer"""
    
    def __init__(self, config: SecureFormerConfig):
        super().__init__()
        self.attention = MultiHeadAttentionSublayer(config)
        self.feed_forward = FeedForwardSublayer(config)

    def forward(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor = None) -> torch.Tensor: # pyright: ignore[reportArgumentType]
        # Sublayer 1: Multi-head Attention + Residual + LayerNorm
        attention_output = self.attention(hidden_states, attention_mask=attention_mask) 
        
        # Sublayer 2: Feed-Forward Network + Residual + LayerNorm
        layer_output = self.feed_forward(attention_output)
        
        return layer_output 


# ============================================================================
# ENCODER STACK: Multiple Encoder Layers
# ============================================================================
class EncoderStack(nn.Module):
    """Stack of transformer encoder layers"""
    
    def __init__(self, config: SecureFormerConfig):
        super().__init__()
        self.layer = nn.ModuleList([
            EncoderBlock(config) for _ in range(config.num_encoder_blocks)
        ])

    def forward(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor = None) -> torch.Tensor: # pyright: ignore[reportArgumentType]
        for layer_module in self.layer:
            hidden_states = layer_module(hidden_states, attention_mask=attention_mask)
        return hidden_states


# ============================================================================
# POOLING & CLASSIFICATION HEAD
# ============================================================================
class Pooler(nn.Module):
    """Extract [CLS] token and apply dense transformation"""
    
    def __init__(self, config: SecureFormerConfig):
        super().__init__()
        self.dense = nn.Linear(config.embed_dim, config.embed_dim)
        self.activation = nn.Tanh()

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        first_token_tensor = hidden_states[:, 0]
        pooled_output = self.dense(first_token_tensor)
        pooled_output = self.activation(pooled_output)
        return pooled_output


class ClassificationHead(nn.Module):
    """Classification head for downstream task"""
    
    def __init__(self, config: SecureFormerConfig):
        super().__init__()
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        self.dense = nn.Linear(config.embed_dim, config.num_classes)

    def forward(self, pooled_output: torch.Tensor) -> torch.Tensor:
        pooled_output = self.dropout(pooled_output)
        logits = self.dense(pooled_output)
        return logits


# ============================================================================
# COMPLETE MODEL: STANDARD ENCODER-ONLY TRANSFORMER
# ============================================================================
class SecureFormer(nn.Module):
    """
    SecureFormer: Encoder-only transformer model for security classification
    
    Encoder Architecture:
    Input → Embeddings → Encoder[Attention + FFN] → Pooler → Classification Head → Output_logits
    """
    
    def __init__(self, config: SecureFormerConfig = None): # type: ignore
        super().__init__()
        
        # Model components following standard transformer architecture
        self.embeddings = Embeddings(config)
        self.encoder = EncoderStack(config)
        self.pooler = Pooler(config)
        self.classifier = ClassificationHead(config)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor = None) -> torch.Tensor: # type: ignore
        """
        Forward pass through the complete model
        
        Args:
            input_ids: Token IDs (batch_size, seq_length)
            attention_mask: Attention mask (batch_size, seq_length)
        
        Returns:
            logits: Classification logits (batch_size, num_classes)
        """
        # Step 1: Embedding Layer
        embedding_output = self.embeddings(input_ids)

        # Step 2: Encoder Stack (N layers × [Attention + FFN])
        encoder_output = self.encoder(embedding_output, attention_mask=attention_mask)

        # Step 3: Pooler
        pooled_output = self.pooler(encoder_output)

        # Step 4: Classification Head
        logits = self.classifier(pooled_output)

        return logits


# ============================================================================
# USAGE EXAMPLE
# ============================================================================
if __name__ == "__main__":
    configs = SecureFormerConfig(
        vocab_size=30522,
        embed_dim=128,
        num_encoder_blocks=2,
        num_attention_heads=4,
        num_classes=15
    )
    
    model = SecureFormer(configs)
    
    batch_size, seq_length = 4, 32
    input_ids = torch.randint(0, configs.vocab_size, (batch_size, seq_length))
    attention_mask = torch.ones((batch_size, seq_length), dtype=torch.long)

    logits = model(input_ids, attention_mask=attention_mask)
    print(f"Input shape: {input_ids.shape}")
    print(f"Output logits shape: {logits.shape}")
    print(f"\n✅ Model uses proper 2-sublayer encoder architecture:")
    print(f"   - Sublayer 1: MultiHeadAttentionSublayer")
    print(f"   - Sublayer 2: FeedForwardSublayer")
