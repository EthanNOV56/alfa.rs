//! Pure-Rust Burn `0.22.1` neural architectures (`ConditionedMlpNet`, `MomentAdversaryNet`,
//! and `CausalConvTransformerNet`), strictly causal and domain-agnostic (`L2a`).

use burn::module::Module;
use burn::nn::attention::{
    MhaInput, MultiHeadAttention, MultiHeadAttentionConfig, generate_autoregressive_mask,
};
use burn::nn::conv::{Conv1d, Conv1dConfig};
use burn::nn::{
    Dropout, DropoutConfig, Gelu, LayerNorm, LayerNormConfig, Linear, LinearConfig, Lstm,
    LstmConfig, PaddingConfig1d, Tanh,
};
use burn::tensor::{Device, Tensor, TensorCreationOptions};

/// Asset-level MLP optionally conditioned on a causal LSTM macro-state encoder.
#[derive(Module, Debug)]
pub struct ConditionedMlpNet {
    macro_lstm: Option<Lstm>,
    hidden_layers: Vec<Linear>,
    hidden_norms: Vec<LayerNorm>,
    dropout: Dropout,
    act: Gelu,
    head: Linear,
}

impl ConditionedMlpNet {
    /// Initialize a `ConditionedMlpNet` on `device`.
    #[must_use]
    pub fn new(
        n_features: usize,
        macro_dim: usize,
        macro_lstm_hidden: usize,
        hidden_dims: &[usize],
        dropout: f64,
        device: &Device,
    ) -> Self {
        let macro_lstm = if macro_lstm_hidden > 0 && macro_dim > 0 {
            Some(LstmConfig::new(macro_dim, macro_lstm_hidden, true).init(device))
        } else {
            None
        };
        let mut in_dim = n_features
            + if macro_lstm.is_some() {
                macro_lstm_hidden
            } else {
                0
            };
        let mut hidden_layers = Vec::with_capacity(hidden_dims.len());
        let mut hidden_norms = Vec::with_capacity(hidden_dims.len());
        for &h in hidden_dims {
            hidden_layers.push(LinearConfig::new(in_dim, h).init(device));
            hidden_norms.push(LayerNormConfig::new(h).init(device));
            in_dim = h;
        }
        let head = LinearConfig::new(in_dim, 1).init(device);
        Self {
            macro_lstm,
            hidden_layers,
            hidden_norms,
            dropout: DropoutConfig::new(dropout).init(),
            act: Gelu::new(),
            head,
        }
    }

    /// Forward pass producing raw scores `[T, N]` from asset features `[T, N, F]` and optional
    /// macro sequence `[1, T_pre + T, M]`, slicing the trailing `T` causal LSTM states starting at
    /// `macro_eval_offset` so evaluation warms smoothly from training macro history without cold reset.
    #[must_use]
    pub fn forward_with_offset(
        &self,
        features: Tensor<3>,
        macro_seq: Option<Tensor<3>>,
        macro_eval_offset: usize,
        is_train: bool,
    ) -> Tensor<2> {
        let [t, n, _f] = features.dims();
        let mut x = if let (Some(lstm), Some(m_seq)) = (&self.macro_lstm, macro_seq) {
            // Strictly forward-only causal LSTM over [1, T_total, M] -> slice [offset..offset + T]
            let (h_seq, _state) = lstm.forward(m_seq, None);
            let [_, _, h_dim] = h_seq.dims();
            let h_tail = if macro_eval_offset > 0 {
                h_seq.slice([0..1, macro_eval_offset..(macro_eval_offset + t), 0..h_dim])
            } else {
                h_seq
            };
            let h_exp = h_tail.reshape([t, 1, h_dim]).expand([t, n, h_dim]);
            Tensor::cat(vec![features, h_exp], 2)
        } else {
            features
        };
        for (lin, norm) in self.hidden_layers.iter().zip(&self.hidden_norms) {
            x = lin.forward(x);
            x = norm.forward(x);
            x = self.act.forward(x);
            if is_train {
                x = self.dropout.forward(x);
            }
        }
        self.head.forward(x).reshape([t, n])
    }

    /// Forward pass producing raw scores `[T, N]` from asset features `[T, N, F]` and optional
    /// macro sequence `[1, T, M]`.
    #[must_use]
    pub fn forward(
        &self,
        features: Tensor<3>,
        macro_seq: Option<Tensor<3>>,
        is_train: bool,
    ) -> Tensor<2> {
        self.forward_with_offset(features, macro_seq, 0, is_train)
    }
}

/// Companion adversary network producing test instruments `g_raw: [T, N, D]` for `MomentMinimax`.
#[derive(Module, Debug)]
pub struct MomentAdversaryNet {
    fc1: Linear,
    act: Tanh,
    fc2: Linear,
}

impl MomentAdversaryNet {
    #[must_use]
    pub fn new(in_dim: usize, hidden_dim: usize, out_dim: usize, device: &Device) -> Self {
        Self {
            fc1: LinearConfig::new(in_dim, hidden_dim).init(device),
            act: Tanh::new(),
            fc2: LinearConfig::new(hidden_dim, out_dim).init(device),
        }
    }

    /// Forward pass producing `[T, N, D]` raw adversary instruments from `[T, N, F]` (+ optional `[1, T, M]`).
    #[must_use]
    pub fn forward(&self, features: Tensor<3>, macro_seq: Option<Tensor<3>>) -> Tensor<3> {
        let [t, n, _f] = features.dims();
        let x = if let Some(m_seq) = macro_seq {
            let [_, _, m_dim] = m_seq.dims();
            let m_exp = m_seq.reshape([t, 1, m_dim]).expand([t, n, m_dim]);
            Tensor::cat(vec![features, m_exp], 2)
        } else {
            features
        };
        let h = self.act.forward(self.fc1.forward(x));
        self.fc2.forward(h)
    }
}

/// Strictly causal 1D convolution + causal multi-head self-attention transformer network.
#[derive(Module, Debug)]
pub struct CausalConvTransformerNet {
    in_proj: Linear,
    causal_conv: Conv1d,
    conv_kernel: usize,
    norm1: LayerNorm,
    attn: MultiHeadAttention,
    norm2: LayerNorm,
    ffn1: Linear,
    ffn2: Linear,
    dropout: Dropout,
    act: Gelu,
    head: Linear,
}

impl CausalConvTransformerNet {
    #[must_use]
    pub fn new(
        n_features: usize,
        d_model: usize,
        n_heads: usize,
        conv_kernel: usize,
        dropout: f64,
        device: &Device,
    ) -> Self {
        let in_proj = LinearConfig::new(n_features, d_model).init(device);
        let causal_conv = Conv1dConfig::new(d_model, d_model, conv_kernel)
            .with_padding(PaddingConfig1d::Valid)
            .init(device);
        let norm1 = LayerNormConfig::new(d_model).init(device);
        let attn = MultiHeadAttentionConfig::new(d_model, n_heads)
            .with_dropout(dropout)
            .init(device);
        let norm2 = LayerNormConfig::new(d_model).init(device);
        let ffn1 = LinearConfig::new(d_model, d_model * 2).init(device);
        let ffn2 = LinearConfig::new(d_model * 2, d_model).init(device);
        let head = LinearConfig::new(d_model, 1).init(device);
        Self {
            in_proj,
            causal_conv,
            conv_kernel,
            norm1,
            attn,
            norm2,
            ffn1,
            ffn2,
            dropout: DropoutConfig::new(dropout).init(),
            act: Gelu::new(),
            head,
        }
    }

    /// Forward pass over strictly causal sequences `[B, seq_len, F]` returning `[B]` scalar scores
    /// read out at the final causal step `seq_len - 1`.
    #[must_use]
    pub fn forward(&self, seqs: Tensor<3>, is_train: bool) -> Tensor<1> {
        let [batch, seq_len, _f] = seqs.dims();
        let dev = seqs.device();
        let dtype = seqs.dtype();
        let h = self.in_proj.forward(seqs); // [B, L, d_model]
        let [_, _, d_model] = h.dims();

        // Strictly causal left-padded Conv1d: position tau depends ONLY on <= tau
        let h_ch = h.swap_dims(1, 2); // [B, d_model, L]
        let h_padded = if self.conv_kernel > 1 {
            let opt = TensorCreationOptions::new(dev.clone()).with_dtype(dtype);
            let left_pad = Tensor::<3>::zeros([batch, d_model, self.conv_kernel - 1], opt);
            Tensor::cat(vec![left_pad, h_ch], 2)
        } else {
            h_ch
        };
        let conv_out = self
            .act
            .forward(self.causal_conv.forward(h_padded))
            .swap_dims(1, 2); // [B, L, d_model]

        let x1 = self.norm1.forward(conv_out);
        let causal_mask = generate_autoregressive_mask(batch, seq_len, &dev);
        let attn_out = self
            .attn
            .forward(MhaInput::self_attn(x1.clone()).mask_attn(causal_mask))
            .context;
        let attn_out = if is_train {
            self.dropout.forward(attn_out)
        } else {
            attn_out
        };
        let res1 = x1.add(attn_out);

        let x2 = self.norm2.forward(res1.clone());
        let mut ff = self.ffn2.forward(self.act.forward(self.ffn1.forward(x2)));
        if is_train {
            ff = self.dropout.forward(ff);
        }
        let out_seq = res1.add(ff); // [B, L, d_model]
        let last = out_seq
            .slice([0..batch, (seq_len - 1)..seq_len, 0..d_model])
            .reshape([batch, d_model]);
        self.head.forward(last).reshape([batch])
    }
}
