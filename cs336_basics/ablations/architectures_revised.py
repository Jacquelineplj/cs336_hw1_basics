import torch
import torch.nn as nn
from einops import rearrange, einsum
import math

class Linear(nn.Module):
    def __init__(self, in_features, out_features, device=None, dtype=None):
        """
        Construct a linear transformation module. This function should accept the following parameters:
        in_features: int final dimension of the input
        out_features: int final dimension of the output
        device: torch.device | None = None Device to store the parameters on
        dtype: torch.dtype | None = None Data type of the parameters
        """
        super().__init__()
        self.W = nn.Parameter(torch.empty(out_features,in_features, device = device, dtype = dtype))
        std = math.sqrt(2/(in_features+out_features))
        nn.init.trunc_normal_(self.W, mean = 0, std = std, a = -3*std, b = 3*std)

    
    def forward(self, x: torch.Tensor) -> torch.Tensor: 
        """
        Apply the linear transformation to the input.
        """
        return einsum(x, self.W, "... d_in, d_out d_in -> ... d_out")

class Embedding(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, device=None, dtype=None):
        """
        Construct an embedding module. 
        This function should accept the following parameters: 
        num_embeddings: int Size of the vocabulary
        embedding_dim: int Dimension of the embedding vectors, i.e., dmodel
        device: torch.device | None = None Device to store the parameters on
        dtype: torch.dtype | None = None Data type of the parameters
        """
        super().__init__()
        self.table = nn.Parameter(torch.empty(num_embeddings, embedding_dim, device = device, dtype = dtype))
        nn.init.trunc_normal_(self.table, mean = 0, std = 1, a = -3, b = 3)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor: 
        """
        Lookup the embedding vectors for the given token IDs
        """
        return self.table[token_ids]

class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-5, device=None, dtype=None):
        """
        Construct the RMSNorm module. This function should accept the following parameters:
        d_model: int Hidden dimension of the model
        eps: float = 1e-5 Epsilon value for numerical stability
        device: torch.device | None = None Device to store the parameters on
        dtype: torch.dtype | None = None Data type of the parameters
        """
        super().__init__()
        self.g = nn.Parameter(torch.ones(d_model, device = device, dtype = dtype))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """ 
        Process an input tensor of shape (batch_size, sequence_length, d_model) 
        and return a tensor of the same shape.
        """
        in_dtype = x.dtype
        x = x.to(torch.float32)

        rms_x = torch.sqrt(torch.sum(torch.square(x), axis = -1)/x.shape[-1] + self.eps)
        rms_x = rearrange(rms_x, "batch_size sequence_length -> batch_size sequence_length 1")
        g = rearrange(self.g, "d_model -> 1 1 d_model")
        res =  x/rms_x*g

        return res.to(in_dtype)

class FFN_SwiGLU(nn.Module):
    def __init__(self,d_model: int, dff: int | None = None):
        super().__init__()
        if dff is None:
            target = (8 * d_model) / 3
            dff = 64 * round(target / 64)  
        self.dff = int(dff)
        self.linear1 = Linear(d_model,dff)
        self.linear2 = Linear(dff,d_model)
        self.GLU = Linear(d_model,dff)


    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """ 
        Process an input tensor of shape (batch_size, sequence_length, d_model) 
        to do pointwise feedforward
        and return a tensor of the same shape.
        """
        w1_x = self.linear1(x)
        silu_x = w1_x * torch.sigmoid(w1_x)
        swiglu_x = silu_x*self.GLU(x)
        return self.linear2(swiglu_x)


class FFN_SiLU(nn.Module):
    def __init__(self,d_model: int, dff: int | None = None):
        super().__init__()
        if dff is None:
            dff = 4 * d_model
        self.dff = int(dff)
        self.linear1 = Linear(d_model,dff)
        self.linear2 = Linear(dff,d_model)


    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """ 
        Process an input tensor of shape (batch_size, sequence_length, d_model) 
        to do pointwise feedforward
        and return a tensor of the same shape.
        """
        w1_x = self.linear1(x)
        silu_x = w1_x * torch.sigmoid(w1_x)
        return self.linear2(silu_x)

class RotaryPositionalEmbedding(nn.Module):
    def __init__(self, theta: float, d_k: int, max_seq_len: int, device=None):
        """
        Construct the RoPE module and create buffers if needed.
        theta: float Θ value for the RoPE
        d_k: int dimension of query and key vectors
        max_seq_len: int Maximum sequence length that will be inputted
        device: torch.device | None = None Device to store the buffer on
        """
        super().__init__()
        self.register_buffer("angle_cache",self._init_angle(theta, d_k, max_seq_len), persistent = False)

    def _init_angle(self,theta: float, d_k: int, max_seq_len) -> torch.Tensor:
        """
        return angle tensors of shape [2,max_seq_len,d_k//2]
        which correspond to the sin and cos of the angle
        """
        pos = torch.arange(max_seq_len)
        pos = rearrange(pos,"max_seq_len -> max_seq_len 1")
        factor = -torch.arange(0,d_k,2)/d_k
        freqs = theta**factor
        freqs = rearrange(freqs,"half_d -> 1 half_d")
        angle = pos * freqs
        sin,cos = torch.sin(angle), torch.cos(angle)
        return torch.stack([sin,cos],axis = 0)

        
    def forward(self, x: torch.Tensor, token_positions: torch.Tensor) -> torch.Tensor:
        """
        Process an input tensor of shape (..., seq_len, d_k) and return a tensor of the same shape.
        Note that you should tolerate x with an arbitrary number of batch dimensions. You should
        assume that the token positions are a tensor of shape (..., seq_len) specifying the token
        positions of x along the sequence dimension.
        """
        x1,x2 = rearrange(x,"... seq_len (d_half xy) -> xy ... seq_len d_half", xy = 2)
        sin,cos = self.angle_cache
        sin,cos = sin[token_positions], cos[token_positions]
        if x1.dim() == cos.dim() + 1:
            sin = sin.unsqueeze(-3)   # -> [B,1,S,d_half]
            cos = cos.unsqueeze(-3)   # -> [B,1,S,d_half]
        x1_rot  = cos * x1 - sin * x2
        x2_rot = sin * x1 + cos * x2
        res = torch.stack([x1_rot,x2_rot], axis = -1)
        return rearrange(res, "... seq_len d_half xy -> ... seq_len (d_half xy)" , xy = 2)

def softmax(x: torch.Tensor, dim: int):
    """
    apply softmax to the i-th dimension of the input
    tensor. The output tensor should have the same shape as the input tensor,
    but its i-th dimension will now have a normalized probability distribution
    """
    max_value = torch.max(x,axis = dim, keepdim = True).values
    normalized_x = torch.exp(x - max_value)
    x_sum = torch.sum(normalized_x, axis = dim, keepdim = True)
    return normalized_x/x_sum

def scaled_dot_product_attention(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, mask = None):
    """
    handle keys and queries of shape (batch_size, ..., seq_len, d_k) 
    and values of shape (batch_size, ..., seq_len, d_v), where ... 
    represents any number of other batch-like dimensions (if provided). 
    The implementation should return an output with the shape (batch_size,
    ..., d_v). 

    also support an optional user-provided boolean mask of shape (seq_len,
    seq_len). The attention probabilities of positions with a mask value of 
    True should collectively sum to 1, and the attention probabilities 
    of positions with a mask value of False should be zero
    """
    score = einsum(Q, K, "... s d_k, ... t d_k -> ... s t")/math.sqrt(Q.shape[-1])
    if mask is not None:
        mask = mask.to(score.device) 
        score = score.masked_fill(~mask, float('-inf'))
    prob = softmax(score,-1)
    return einsum(prob, V, "... s t, ... t d_v -> ... s d_v")

class MHA(nn.Module):
    def __init__(self, d_model: int, num_heads: int,  use_rope = True, max_seq_len = 2048, theta = 10000):
        """
        d_model: int Dimensionality of the Transformer block inputs.
        num_heads: int Number of heads to use in multi-head self-attention. 
        """
        assert d_model%num_heads == 0, "d_model must be multiple of num_heads"
        super().__init__()
        self.head_dim = d_model//num_heads
        self.d_model = d_model
        self.num_heads = num_heads

        self.q_proj = Linear(d_model,d_model)
        self.k_proj = Linear(d_model,d_model)
        self.v_proj = Linear(d_model,d_model)
        self.out_proj = Linear(d_model,d_model)

        if use_rope:
            self.rope = RotaryPositionalEmbedding(theta, self.head_dim, max_seq_len)
        self.use_rope = use_rope
    def forward(self, x: torch.Tensor, token_positions = None):
        """
        x: torch.Tensor [batch_size,seq_len,d_model] token tensor
        """
        seq_len = x.shape[-2]
        if token_positions is None:
            token_positions = torch.arange(seq_len,dtype = torch.long)
            token_positions = token_positions.expand(*x.shape[:-1])
        
        Q = self.q_proj(x)
        Q = rearrange(Q,"batch_size seq_len (num_heads head_dim) -> batch_size num_heads seq_len head_dim", num_heads = self.num_heads)
        if self.use_rope:
            Q = self.rope(Q,token_positions)
        K = self.k_proj(x)
        K = rearrange(K,"batch_size seq_len (num_heads head_dim) -> batch_size num_heads seq_len head_dim", num_heads = self.num_heads)
        if self.use_rope:
            K = self.rope(K,token_positions)
        V = self.v_proj(x)
        V = rearrange(V,"batch_size seq_len (num_heads head_dim) -> batch_size num_heads seq_len head_dim", num_heads = self.num_heads)
        mask = ~ torch.triu(torch.ones(seq_len,seq_len, dtype=torch.bool),diagonal = 1)
        output = scaled_dot_product_attention(Q,K,V,mask)
        output = rearrange(output, "batch_size num_heads seq_len head_dim -> batch_size seq_len (num_heads head_dim)")
        output = self.out_proj(output)
        return output

class Transformer_Block(nn.Module):
    def __init__(self, d_model: int, num_heads: int, dff: int, max_seq_len: int, theta: float):
        """
        d_model: int Dimensionality of the Transformer block inputs.
        num_heads: int Number of heads to use in multi-head self-attention.
        d_ff: int Dimensionality of the position-wise feed-forward inner layer
        """
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.norm2 = RMSNorm(d_model)
        self.mha = MHA(d_model, num_heads, True, max_seq_len, theta)
        self.ffn = FFN_SwiGLU(d_model, dff)
    
    def forward(self,x):
        x = x + self.mha(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x

class Transformer_Lm(nn.Module):
    def __init__(
        self, 
        vocab_size: int, 
        context_length: int, 
        d_model: int,
        num_layers: int,
        num_heads: int,
        d_ff: int,
        rope_theta: float):
        super().__init__()
        self.embedding = Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList([Transformer_Block(d_model,num_heads,d_ff,context_length,rope_theta) for _ in range(num_layers)])
        self.norm = RMSNorm(d_model)
        self.output_linear = Linear(d_model,vocab_size)
    def forward(self, x: torch.Tensor):
        x_embed = self.embedding(x)
        for block in self.blocks:
            x_embed = block(x_embed)
        score = self.output_linear(self.norm(x_embed))
        return score


class Transformer_Block_woNorm(nn.Module):
    def __init__(self, d_model: int, num_heads: int, dff: int, max_seq_len: int, theta: float):
        """
        d_model: int Dimensionality of the Transformer block inputs.
        num_heads: int Number of heads to use in multi-head self-attention.
        d_ff: int Dimensionality of the position-wise feed-forward inner layer
        """
        super().__init__()
        self.mha = MHA(d_model, num_heads, True, max_seq_len, theta)
        self.ffn = FFN_SwiGLU(d_model, dff)
    
    def forward(self,x):
        x = x + self.mha(x)
        x = x + self.ffn(x)
        return x

class Transformer_Lm_woNorm(nn.Module):
    def __init__(
        self, 
        vocab_size: int, 
        context_length: int, 
        d_model: int,
        num_layers: int,
        num_heads: int,
        d_ff: int,
        rope_theta: float):
        super().__init__()
        self.embedding = Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList([Transformer_Block_woNorm(d_model,num_heads,d_ff,context_length,rope_theta) for _ in range(num_layers)])
        self.output_linear = Linear(d_model,vocab_size)
    def forward(self, x: torch.Tensor):
        x_embed = self.embedding(x)
        for block in self.blocks:
            x_embed = block(x_embed)
        score = self.output_linear(x_embed)
        return score

class Transformer_Block_postNorm(nn.Module):
    def __init__(self, d_model: int, num_heads: int, dff: int, max_seq_len: int, theta: float):
        """
        d_model: int Dimensionality of the Transformer block inputs.
        num_heads: int Number of heads to use in multi-head self-attention.
        d_ff: int Dimensionality of the position-wise feed-forward inner layer
        """
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.norm2 = RMSNorm(d_model)
        self.mha = MHA(d_model, num_heads, True, max_seq_len, theta)
        self.ffn = FFN_SwiGLU(d_model, dff)
    
    def forward(self,x):
        x = self.norm1(x + self.mha(x))
        x = self.norm2(x + self.ffn(x))
        return x


class Transformer_Lm_postNorm(nn.Module):
    def __init__(
        self, 
        vocab_size: int, 
        context_length: int, 
        d_model: int,
        num_layers: int,
        num_heads: int,
        d_ff: int,
        rope_theta: float):
        super().__init__()
        self.embedding = Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList([Transformer_Block_postNorm(d_model,num_heads,d_ff,context_length,rope_theta) for _ in range(num_layers)])
        self.norm = RMSNorm(d_model)
        self.output_linear = Linear(d_model,vocab_size)
    def forward(self, x: torch.Tensor):
        x_embed = self.embedding(x)
        for block in self.blocks:
            x_embed = block(x_embed)
        score = self.output_linear(self.norm(x_embed))
        return score

class Transformer_Block_wopositionalEmbedding(nn.Module):
    def __init__(self, d_model: int, num_heads: int, dff: int, max_seq_len: int, theta: float):
        """
        d_model: int Dimensionality of the Transformer block inputs.
        num_heads: int Number of heads to use in multi-head self-attention.
        d_ff: int Dimensionality of the position-wise feed-forward inner layer
        """
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.norm2 = RMSNorm(d_model)
        self.mha = MHA(d_model, num_heads, False, max_seq_len, theta)
        self.ffn = FFN_SwiGLU(d_model, dff)
    
    def forward(self,x):
        x = x + self.mha(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x

class Transformer_Lm_wopositionalEmbedding(nn.Module):
    def __init__(
        self, 
        vocab_size: int, 
        context_length: int, 
        d_model: int,
        num_layers: int,
        num_heads: int,
        d_ff: int,
        rope_theta: float):
        super().__init__()
        self.embedding = Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList([Transformer_Block_wopositionalEmbedding(d_model,num_heads,d_ff,context_length,rope_theta) for _ in range(num_layers)])
        self.norm = RMSNorm(d_model)
        self.output_linear = Linear(d_model,vocab_size)
    def forward(self, x: torch.Tensor):
        x_embed = self.embedding(x)
        for block in self.blocks:
            x_embed = block(x_embed)
        score = self.output_linear(self.norm(x_embed))
        return score



class Transformer_Block_SiLU(nn.Module):
    def __init__(self, d_model: int, num_heads: int, dff: int, max_seq_len: int, theta: float):
        """
        d_model: int Dimensionality of the Transformer block inputs.
        num_heads: int Number of heads to use in multi-head self-attention.
        d_ff: int Dimensionality of the position-wise feed-forward inner layer
        """
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.norm2 = RMSNorm(d_model)
        self.mha = MHA(d_model, num_heads, True, max_seq_len, theta)
        self.ffn = FFN_SiLU(d_model, dff)
    
    def forward(self,x):
        x = x + self.mha(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x

class Transformer_Lm_SiLU(nn.Module):
    def __init__(
        self, 
        vocab_size: int, 
        context_length: int, 
        d_model: int,
        num_layers: int,
        num_heads: int,
        d_ff: int,
        rope_theta: float):
        super().__init__()
        self.embedding = Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList([Transformer_Block_SiLU(d_model,num_heads,d_ff,context_length,rope_theta) for _ in range(num_layers)])
        self.norm = RMSNorm(d_model)
        self.output_linear = Linear(d_model,vocab_size)
    def forward(self, x: torch.Tensor):
        x_embed = self.embedding(x)
        for block in self.blocks:
            x_embed = block(x_embed)
        score = self.output_linear(self.norm(x_embed))
        return score
