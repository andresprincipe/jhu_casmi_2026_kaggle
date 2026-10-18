class PeakEmbedder(nn.Module):
    """embed (m/z, intensity) peak pairs with sinusoidal embeddings from Voronov et al"""
    def __init__(self, d_model, dropout, sin_dim=None, mz_log_lims=(-2., 3.), mz_log_power=1.0):
        super().__init__()
        sin_dim = sin_dim if sin_dim is not None else d_model
        self.dropout = dropout

        wavelength = torch.pow(
            10,
            (mz_log_lims[1] - mz_log_lims[0]) * torch.pow(
                torch.linspace(0, 1, int(sin_dim / 2)),
                mz_log_power,
            ) + mz_log_lims[0],
        )
        frequency = 2 * np.pi / wavelength
        self._frequency = nn.Parameter(frequency, requires_grad=False)
        self._ff_block_1 = nn.Sequential(*[
            nn.Linear(sin_dim, d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.Dropout(dropout),
        ])
        self._ff_block_2 = nn.Sequential(*[
            nn.Linear(d_model+1, d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.Dropout(dropout),
        ])

    def forward(self, mz_tensor, intensity_tensor):
        # "mz embedding" embeds just the m/z value
        omega_mz = self._frequency.view(
            *(1 for _ in range(mz_tensor.ndim)), -1
        ) * mz_tensor.unsqueeze(-1)
        sin = torch.sin(omega_mz)
        cos = torch.cos(omega_mz)
        mz_vecs = torch.cat([sin, cos], dim=-1)
        mz_embeds = self._ff_block_1(mz_vecs)

        # "peak embedding" embeds both the m/z and intensity
        peak_embeds = torch.cat([mz_embeds, intensity_tensor.unsqueeze(2)], dim=2)
        return self._ff_block_2(peak_embeds)


class SpectrumEncoder(nn.Module):
    """"""
    def __init__(self, embed_dim, n_heads, n_layers, dim_feedforward=None, dropout=0.1, activation='relu'):
        super().__init__()
        dim_feedforward = dim_feedforward if dim_feedforward is not None else 4 * embed_dim
        self.encoder = TransformerEncoder(
            TransformerEncoderLayer(
                embed_dim,
                n_heads,
                dim_feedforward=dim_feedforward,
                batch_first=True,
                dropout=dropout,
                activation=activation,
            ),
            n_layers,
        )
        self.init_weights()

    def forward(self, sequence_input, attention_mask):
        pad_mask = (attention_mask == 0)
        return self.encoder(sequence_input, src_key_padding_mask=pad_mask)

    def init_weights(self):
        for layer in self.encoder.layers:
            for name, mod in layer.named_modules():
                if isinstance(mod, nn.Linear):
                    nn.init.xavier_uniform_(mod.weight)
                    if mod.bias is not None:
                        nn.init.constant_(mod.bias, 0.0)
                elif isinstance(mod, nn.LayerNorm):
                    nn.init.constant_(mod.weight, 1.0)
                    if mod.bias is not None:
                        nn.init.constant_(mod.bias, 0.0)


class SmilesDecoder(nn.Module):
    """Decodes molecule smiles"""
    def __init__(
        self,
        embed_dim,
        vocab_size,
        n_layers,
        n_heads,
        pad_token_id=1,
        bos_token_id=0,
        eos_token_id=2,
        dim_feedforward=None,
        dropout=0.1,
        activation='gelu',
        validate_n_samples=10,
        predict_n_samples=25
    ):
        super().__init__()
        self.bos_token_id = bos_token_id
        self.pad_token_id = pad_token_id
        self.eos_token_id = eos_token_id
        self.vocab_size = vocab_size
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.embed_dim = embed_dim
        dim_feedforward = dim_feedforward if dim_feedforward is not None else 4 * self.embed_dim
        self.n_samples_per_stage = {'validate': validate_n_samples, 'predict': predict_n_samples}

        self.wte = nn.Embedding(vocab_size, self.embed_dim, padding_idx=self.pad_token_id)
        self.decoder = nn.TransformerDecoder(
            decoder_layer=nn.TransformerDecoderLayer(
                d_model=self.embed_dim,
                dim_feedforward=dim_feedforward,
                nhead=self.n_heads,
                dropout=dropout,
                activation=activation,
                batch_first=True,
            ),
            num_layers=self.n_layers,
        )
        self.lm_head = nn.Linear(self.embed_dim, vocab_size, bias=False)
        self.init_weights()

    def init_weights(self):
        torch.nn.init.zeros_(self.lm_head.weight) # zero out classifier weights to start
        torch.nn.init.normal_(self.wte.weight, mean=0.0, std=1.0)
        # if self.wte.weight.device.type == "cuda": # save memory by casting embeddings to bf16
        #     self.wte.to(dtype=torch.bfloat16)
        for layer in self.decoder.layers:
            for name, mod in layer.named_modules():
                if isinstance(mod, nn.Linear):
                    nn.init.xavier_uniform_(mod.weight)
                    if mod.bias is not None:
                        nn.init.constant_(mod.bias, 0.0)
                elif isinstance(mod, nn.LayerNorm):
                    nn.init.constant_(mod.weight, 1.0)
                    if mod.bias is not None:
                        nn.init.constant_(mod.bias, 0.0)

    def forward(self, idx, encoder_outputs, encoder_attention_mask, structure_tokens=None):
        encoder_pad_mask = (encoder_attention_mask == 0)
        softcap = 15
        tgt = self.wte(idx)

        if structure_tokens is not None:
            tgt_mask = nn.Transformer.generate_square_subsequent_mask(tgt.shape[1])
        else:
            tgt_mask = None

        x = self.decoder(
            tgt=tgt,
            memory=encoder_outputs,
            tgt_mask=tgt_mask,
            memory_key_padding_mask=encoder_pad_mask,
        )
        logits = self.lm_head(x)
        logits = softcap * torch.tanh(logits / softcap)
        logits = logits.float()

        output_dict = {
            'logits': logits,
        }
        if structure_tokens is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                structure_tokens.view(-1),
                ignore_index=self.pad_token_id,
                reduction='mean'
            )
            output_dict['loss'] = loss
        return output_dict

    @torch.inference_mode()
    def generate(
        self,
        encoder_states,
        encoder_mask,
        n_samples=1,
        max_new_tokens=50,
        temperature=1.0,
    ):
        """simple sampling based generation with temperature control"""
        B, S, D = encoder_states.shape

        idx = torch.ones_like(encoder_states[:, :1, 0]).long() * self.bos_token_id
        logprob = torch.zeros_like(encoder_states[:, :1, 0])

        idx = idx.expand(-1, n_samples).reshape(B * n_samples, -1)
        idx_next = idx
        logprob_expanded = logprob.expand(-1, n_samples).reshape(B * n_samples, -1)
        eos_generated = idx[:, -1] == self.eos_token_id

        encoder_states = (
            encoder_states.unsqueeze(1)
            .expand(-1, n_samples, -1, -1)
            .reshape(1, B * n_samples, S, D)
            .squeeze(0)
        )
        encoder_mask = (
            encoder_mask.unsqueeze(1)
            .expand(-1, n_samples, -1)
            .reshape(1, B * n_samples, S)
            .squeeze(0)
        )
        for _ in range(max_new_tokens):
            # forward the model to get the logits for the index in the sequence
            logits = self.forward(
                idx_next,
                encoder_states,
                encoder_mask,
                structure_tokens=None,
            )['logits']
            # pluck the logits at the final step and scale by desired temperature
            rescaled_logits = (logits[:, -1, :] / temperature).log_softmax(dim=-1)
            logits = logits[:, -1, :].log_softmax(dim=-1)

            if eos_generated.sum() > 0:
                logits[eos_generated, :] = -float("Inf")
                logits[eos_generated, self.eos_token_id] = 0

                rescaled_logits[eos_generated, :] = -float("Inf")
                rescaled_logits[eos_generated, self.eos_token_id] = 0

            # sample from the distribution
            idx_next = torch.multinomial(rescaled_logits.softmax(dim=-1), num_samples=1)
            token_logits_next = torch.take_along_dim(logits, idx_next, dim=1)

            # append sampled index to the running sequence and continue
            idx = torch.cat((idx, idx_next), dim=1)
            logprob_expanded = torch.cat((logprob_expanded, token_logits_next), dim=1)
            eos_generated = idx[:, -1] == self.eos_token_id
            if eos_generated.sum() == len(eos_generated):
                break

            if (idx == self.eos_token_id).max(axis=-1).values.sum() == idx.shape[0]:
                break

        _, L = idx.shape
        return idx.reshape(B, n_samples, L), logprob_expanded.sum(dim=-1).reshape(
            B, n_samples
        )