import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.fft
from entmax import entmax_bisect
from layers.revin import RevIN


class TemporalInceptionEmbed(nn.Module):
    def __init__(self, seq_len, d_model, dropout=0.1):
        super().__init__()

        self.global_proj = nn.Linear(seq_len, d_model)

        channels = d_model // 4

        self.conv_1 = nn.Conv1d(1, channels, kernel_size=1)
        self.conv_3 = nn.Conv1d(1, channels, kernel_size=3, padding=1)
        self.conv_5 = nn.Conv1d(1, channels, kernel_size=5, padding=2)
        self.conv_7 = nn.Conv1d(1, channels, kernel_size=7, padding=3)

        self.fusion_series = nn.Linear(d_model + channels * 4, d_model)

        self.time_proj = nn.Sequential(
            nn.Linear(seq_len * d_model, d_model),
            nn.LeakyReLU(0.2),
            nn.Linear(d_model, d_model),
            nn.Dropout(dropout)
        )

        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x, time_emb=None):
        B, N, L = x.shape

        global_feat = self.global_proj(x)

        x_reshaped = x.reshape(B * N, 1, L)

        out_1 = F.leaky_relu(self.conv_1(x_reshaped), 0.2)
        local_1 = torch.max(out_1, dim=-1)[0].reshape(B, N, -1)

        out_3 = F.leaky_relu(self.conv_3(x_reshaped), 0.2)
        local_3 = torch.max(out_3, dim=-1)[0].reshape(B, N, -1)

        out_5 = F.leaky_relu(self.conv_5(x_reshaped), 0.2)
        local_5 = torch.max(out_5, dim=-1)[0].reshape(B, N, -1)

        out_7 = F.leaky_relu(self.conv_7(x_reshaped), 0.2)
        local_7 = torch.max(out_7, dim=-1)[0].reshape(B, N, -1)

        series_emb = self.fusion_series(
            torch.cat([global_feat, local_1, local_3, local_5, local_7], dim=-1)
        )

        if time_emb is not None:
            t_flat = time_emb.reshape(B, -1)
            t_vec = self.time_proj(t_flat)
            t_vec = t_vec.unsqueeze(1)
            final_emb = series_emb + t_vec
        else:
            final_emb = series_emb

        return self.norm(self.dropout(final_emb))


class RMSNorm(nn.Module):
    def __init__(self, d_model, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.scale = nn.Parameter(torch.ones(d_model))

    def forward(self, x):
        norm_x = torch.mean(x.pow(2), dim=-1, keepdim=True)
        x_normed = x * torch.rsqrt(norm_x + self.eps)
        return self.scale * x_normed


class EfficientFreqExtractor(nn.Module):
    def __init__(self, seq_len, d_freq_emb=64):
        super().__init__()

        self.freq_len = seq_len // 2 + 1
        self.cutoff = int(self.freq_len * 0.75)

        self.freq_projector = nn.Sequential(
            nn.Linear(self.cutoff * 2, d_freq_emb),
            nn.ReLU(),
            nn.Linear(d_freq_emb, d_freq_emb)
        )

        self.affinity_projector = nn.Linear(d_freq_emb, d_freq_emb // 4)

    def forward(self, x_transposed):
        x_fft = torch.fft.rfft(x_transposed, dim=-1)

        x_fft = x_fft[:, :, :self.cutoff]

        ampl = torch.abs(x_fft)
        phase = torch.angle(x_fft)

        freq_feat = torch.cat([ampl, phase], dim=-1)

        freq_emb = self.freq_projector(freq_feat)

        aff_feat = self.affinity_projector(freq_emb)
        aff_feat = F.normalize(aff_feat, p=2, dim=-1)

        affinity_matrix = torch.matmul(aff_feat, aff_feat.transpose(-1, -2))

        return freq_emb, affinity_matrix


class AdaptiveAlphaHyperNet(nn.Module):
    def __init__(self, d_freq_emb, n_heads):
        super().__init__()
        self.n_heads = n_heads
        self.alpha_learner = nn.Sequential(
            nn.Linear(d_freq_emb, 32),
            nn.Tanh(),
            nn.Linear(32, n_heads)
        )

    def forward(self, freq_emb):
        global_context = torch.mean(freq_emb, dim=1)
        logits = self.alpha_learner(global_context)
        alpha = 1.0 + torch.sigmoid(logits) * 0.99
        return alpha.view(-1, self.n_heads, 1, 1)


class FASTAttention(nn.Module):
    def __init__(self, d_model, n_heads, d_freq_emb=64, dropout=0.1):
        super().__init__()
        self.d_k = d_model // n_heads
        self.n_heads = n_heads
        self.W_QKV = nn.Linear(d_model, 3 * d_model)
        self.W_O = nn.Linear(d_model, d_model)
        self.lambda_param = nn.Parameter(torch.tensor(0.5))
        self.hyper_net = AdaptiveAlphaHyperNet(d_freq_emb, n_heads)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, freq_emb, affinity_matrix):
        batch_size, n_vars, _ = x.shape

        qkv = self.W_QKV(x).view(batch_size, n_vars, 3, self.n_heads, self.d_k)

        q = qkv[:, :, 0].transpose(1, 2)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / (self.d_k ** 0.5)
        scores = scores + self.lambda_param * affinity_matrix.unsqueeze(1)

        alpha = self.hyper_net(freq_emb)

        attn_weights = entmax_bisect(scores, alpha, dim=-1, n_iter=12)
        attn_weights = self.dropout(attn_weights)

        context = torch.matmul(attn_weights, v)
        context = context.transpose(1, 2).contiguous().view(batch_size, n_vars, -1)

        return self.W_O(context)


class SeriesDecomp(nn.Module):
    def __init__(self, kernel_size):
        super(SeriesDecomp, self).__init__()
        self.moving_avg = nn.AvgPool1d(kernel_size=kernel_size, stride=1, padding=0)
        self.padding = (kernel_size - 1) // 2

    def forward(self, x):
        x = x.permute(0, 2, 1)

        front = x[:, :, 0:1].repeat(1, 1, self.padding)
        end = x[:, :, -self.padding:]

        x_padded = torch.cat([front, x, end], dim=-1)

        trend = self.moving_avg(x_padded)
        seasonal = x - trend

        return seasonal.permute(0, 2, 1), trend.permute(0, 2, 1)


class FASTLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_freq_emb=64, dropout=0.1):
        super().__init__()

        self.attn = FASTAttention(d_model, n_heads, d_freq_emb, dropout)
        self.norm1 = RMSNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)

        self.ffn_hidden = 4 * d_model
        self.linear1 = nn.Linear(d_model, self.ffn_hidden)
        self.linear2 = nn.Linear(self.ffn_hidden, d_model)
        self.dropout2 = nn.Dropout(dropout)
        self.norm2 = RMSNorm(d_model)

        self.freq_gate = nn.Linear(d_freq_emb, self.ffn_hidden)

    def forward(self, x, freq_emb, affinity_matrix):
        residual = x

        x = self.attn(x, freq_emb, affinity_matrix)
        x = self.dropout1(x)
        x = self.norm1(x + residual)

        residual = x

        h = self.linear1(x)
        gate = torch.sigmoid(self.freq_gate(freq_emb))
        h = F.gelu(h) * gate
        h = self.linear2(h)
        h = self.dropout2(h)

        x = self.norm2(h + residual)

        return x


class Model(nn.Module):
    def __init__(self, configs, d_model=256, n_heads=4, layers=2, d_freq_emb=32, dropout=0.1):
        super().__init__()

        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.revin = RevIN(configs.enc_in)
        self.emb_len_hour = configs.hour_length
        self.emb_len_day = configs.day_length

        self.decomp = SeriesDecomp(kernel_size=25)
        self.trend_proj = nn.Linear(self.seq_len, self.pred_len)

        self.seasonal_embedding = TemporalInceptionEmbed(self.seq_len, d_model, dropout)

        self.variate_emb = nn.Embedding(configs.enc_in, d_model)
        self.dropout = nn.Dropout(dropout)

        self.freq_extractor = EfficientFreqExtractor(self.seq_len, d_freq_emb)

        self.layers = nn.ModuleList([
            FASTLayer(d_model, n_heads, d_freq_emb, dropout)
            for _ in range(configs.layers)
        ])

        self.seasonal_proj = nn.Linear(d_model, self.pred_len)
        self.hour_emb = nn.Embedding(configs.hour_length, d_model)
        self.day_emb = nn.Embedding(configs.day_length, d_model)

    def forward(self, x, hour_index, day_index=None):
        x = self.revin(x, 'norm')

        seasonal, trend = self.decomp(x)

        trend_trans = trend.permute(0, 2, 1)
        pred_trend = self.trend_proj(trend_trans)

        sea_trans = seasonal.permute(0, 2, 1)
        freq_emb, affinity_matrix = self.freq_extractor(sea_trans)

        if hour_index.dim() == 1:
            hour_index = hour_index.unsqueeze(1).repeat(1, self.seq_len)
        elif hour_index.shape[1] == 1 and self.seq_len > 1:
            hour_index = hour_index.repeat(1, self.seq_len)

        h_emb = self.hour_emb(hour_index)

        if torch.all(day_index != -1):
            time_feat = h_emb
        else:
            time_feat = h_emb

        enc_out = self.seasonal_embedding(sea_trans, time_emb=time_feat)

        var_ids = torch.arange(x.shape[2], device=x.device)
        enc_out = enc_out + self.variate_emb(var_ids).unsqueeze(0)
        enc_out = self.dropout(enc_out)

        for layer in self.layers:
            enc_out = layer(enc_out, freq_emb, affinity_matrix)

        pred_seasonal = self.seasonal_proj(enc_out)

        pred = pred_trend + pred_seasonal
        pred = pred.permute(0, 2, 1)
        pred = self.revin(pred, 'denorm')

        return pred