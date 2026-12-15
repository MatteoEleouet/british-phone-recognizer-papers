# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
"""Layer-weighted CTC head (METHODOLOGY.md §4.3, S11): the output layer reads a learned softmax-weighted sum of every
hidden layer of the (frozen) wav2vec2 encoder, as the SUPERB benchmark's downstream heads do (Yang et al. 2021),
instead of the last layer alone. Round 1-2 showed that only a frozen backbone keeps learners' errors detectable; the
last layer is also the most contextual one, and middle layers hold more phonetic detail.

Each layer's residual stream goes through the encoder's own final layer norm (the stable-layer-norm variant applies
it after the last block only) so that every layer is read in the output layer's space. The weights start either
almost one-hot on the last layer (« last »: training starts from the plain CTC head, but Adam moves a logit by about
the learning rate per step, 1e-4, against a gap of 12, so the weights never leave the last layer; round 3's first
runs) or uniform (« uniform », SUPERB's
initialisation; finetune.py --layer-init uniform, with its own learning rate, --mix-lr-scale). The checkpoint's config carries
layer_weighted = true; load_ctc() picks the right class for any checkpoint.

Also limit_attention, the attention window of METHODOLOGY.md §4.43 and §4.49, shared by logits.py (reading) and
finetune.py (training); random_attention (§4.63, and §4.72's self + random keys) and shifted_band (§4.72), read by logits.py.
"""
import torch
from transformers import Wav2Vec2Config, Wav2Vec2ForCTC
from transformers.modeling_outputs import CausalLMOutput


class LayerWeightedCTC(Wav2Vec2ForCTC):
    def __init__(self, config):
        super().__init__(config)
        self.lm_head_mix = torch.nn.Parameter(self.initial_mix(config))

    @staticmethod
    def initial_mix(config, mode="last"):
        init = torch.zeros(config.num_hidden_layers + 1)
        if mode == "last":
            init[-1] = 12.0  # softmax ≈ 0.9998 on the last layer
        return init

    def mixed(self, input_values, attention_mask=None):
        o = self.wav2vec2(input_values, attention_mask=attention_mask, output_hidden_states=True)
        hs = o.hidden_states
        norm = self.wav2vec2.encoder.layer_norm
        stack = torch.stack([norm(h) for h in hs[:-1]] + [hs[-1]], 0)
        w = torch.softmax(self.lm_head_mix, 0).to(stack.dtype)
        return (w[:, None, None, None] * stack).sum(0)

    def forward(self, input_values, attention_mask=None, labels=None, **kwargs):
        logits = self.lm_head(self.dropout(self.mixed(input_values, attention_mask)))
        loss = None
        if labels is not None:
            mask = attention_mask if attention_mask is not None else torch.ones_like(input_values, dtype=torch.long)
            input_lengths = self._get_feat_extract_output_lengths(mask.sum(-1)).to(torch.long)
            labels_mask = labels >= 0
            log_probs = torch.nn.functional.log_softmax(logits, dim=-1, dtype=torch.float32).transpose(0, 1)
            with torch.backends.cudnn.flags(enabled=False):
                loss = torch.nn.functional.ctc_loss(log_probs, labels.masked_select(labels_mask), input_lengths,
                                                    labels_mask.sum(-1), blank=self.config.pad_token_id,
                                                    reduction=self.config.ctc_loss_reduction,
                                                    zero_infinity=self.config.ctc_zero_infinity)
        return CausalLMOutput(loss=loss, logits=logits)


def limit_attention(encoder, k, first, last):
    """In layers first to last (from 1), a frame attends only to frames at most k away. Returns the list its hooks append
    to at each call, so that a window that never applies is caught (a layer skipped by LayerDrop is not called).

    The band is added to the additive mask the encoder already passes to its layers (padding keys at the dtype's minimum,
    in the hidden states' dtype: fp32, or bf16 under autocast), so padding stays masked in a batch. A padding frame
    further than k from any real frame has every key masked, and two minima added overflow to -inf; a row of -inf only
    would give NaN, which reaches real frames in the next layer as 0 x NaN. The sum is clamped back to the minimum, so the
    mask holds no -inf for any attention kernel and a fully masked row is finite (uniform attention); such rows are
    padding frames, which real frames give a weight of exactly 0 and nothing reads."""
    assert 1 <= first <= last <= len(encoder.layers), f"layers {first}-{last} of {len(encoder.layers)}"
    calls = []

    def band(layer, args, kwargs):
        calls.append(layer)
        hidden, padding = args[0], kwargs.get("attention_mask")
        dtype = hidden.dtype if padding is None else padding.dtype
        lowest = torch.finfo(dtype).min
        at = torch.arange(hidden.shape[1], device=hidden.device)
        far = torch.zeros(1, 1, len(at), len(at), device=hidden.device, dtype=dtype).masked_fill(
            (at[:, None] - at[None, :]).abs() > k, lowest)
        kwargs["attention_mask"] = far if padding is None else (padding + far).clamp(min=lowest)
        return args, kwargs
    for layer in encoder.layers[first - 1:last]:
        layer.register_forward_pre_hook(band, with_kwargs=True)
    return calls


def random_attention(encoder, k, first, last, draw, keep_self=False):
    """The control of limit_attention (METHODOLOGY.md §4.63): in layers first to last (from 1), each query frame t keeps as many
    keys as the band |t-s| <= k keeps (n_t, fewer at the edges), drawn uniformly without replacement among all frames, and the
    rest are masked. Drawn on the GPU, independently for each layer, from a CUDA generator seeded with 1000 x draw + layer, so
    the pattern depends only on the draw, the layer and the length. For one utterance at a time (no padding: the masks would
    not be the same in a batch). Returns the list its hooks append to, as limit_attention does.

    keep_self (§4.72, mask a): each query keeps itself and n_t - 1 other keys drawn uniformly among the other frames, from the
    same generator and the same uniform numbers (the frame itself is put first in the row's random order)."""
    assert 1 <= first <= last <= len(encoder.layers), f"layers {first}-{last} of {len(encoder.layers)}"
    calls = []

    def hook(number):
        def rand(layer, args, kwargs):
            calls.append(layer)
            hidden, padding = args[0], kwargs.get("attention_mask")
            assert padding is None or hidden.shape[0] == 1, "random_attention: one utterance at a time"
            dtype = hidden.dtype if padding is None else padding.dtype
            lowest, T, dev = torch.finfo(dtype).min, hidden.shape[1], hidden.device
            at = torch.arange(T, device=dev)
            keep = (torch.clamp(at, max=k) + torch.clamp(T - 1 - at, max=k) + 1)  # n_t, the band's count in row t
            g = torch.Generator(device=dev).manual_seed(1000 * draw + number)
            u = torch.rand((T, T), generator=g, device=dev)
            if keep_self:  # uniform numbers lie in [0, 1): the frame itself comes first, the others in their random order
                u.diagonal().fill_(-1.0)
            order = u.argsort(1)[:, :2 * k + 1]  # a random order of the keys of each row
            chosen = torch.arange(order.shape[1], device=dev)[None] < keep[:, None]
            far = torch.full((T, T), lowest, device=dev, dtype=dtype)
            far[at[:, None].expand_as(order)[chosen], order[chosen]] = 0
            assert bool(((far == 0).sum(1) == keep).all()), "random_attention: a row keeps another number of keys than the band"
            assert not keep_self or bool((far.diagonal() == 0).all()), "random_attention: a frame lost itself"
            far = far[None, None]
            kwargs["attention_mask"] = far if padding is None else (padding + far).clamp(min=lowest)
            return args, kwargs
        return rand
    for number in range(first, last + 1):
        encoder.layers[number - 1].register_forward_pre_hook(hook(number), with_kwargs=True)
    return calls


def shifted_band(encoder, near, far_, first, last):
    """§4.72, mask b: in layers first to last (from 1), a frame t attends only to the frames s with near <= |t - s| <= far_ (never
    itself or its nearer neighbours), added to the encoder's padding mask as limit_attention does (a fully masked row, which only
    an utterance shorter than about 2 x near frames can hold, is finite: uniform attention). Returns the list its hooks append
    to, as limit_attention does."""
    assert 1 <= first <= last <= len(encoder.layers), f"layers {first}-{last} of {len(encoder.layers)}"
    assert 1 <= near <= far_, f"band {near}-{far_}"
    calls = []

    def band(layer, args, kwargs):
        calls.append(layer)
        hidden, padding = args[0], kwargs.get("attention_mask")
        dtype = hidden.dtype if padding is None else padding.dtype
        lowest = torch.finfo(dtype).min
        at = torch.arange(hidden.shape[1], device=hidden.device)
        d = (at[:, None] - at[None, :]).abs()
        mask = torch.zeros(1, 1, len(at), len(at), device=hidden.device, dtype=dtype).masked_fill((d < near) | (d > far_), lowest)
        kwargs["attention_mask"] = mask if padding is None else (padding + mask).clamp(min=lowest)
        return args, kwargs
    for layer in encoder.layers[first - 1:last]:
        layer.register_forward_pre_hook(band, with_kwargs=True)
    return calls


def load_ctc(source, layer_weighted=None, layer_init="last", **kwargs):
    """A CTC checkpoint with the right class: layer-weighted when its config says so (or when asked, from a plain
    checkpoint, whose mixing weights then start on the last layer)."""
    config = Wav2Vec2Config.from_pretrained(source)
    want = layer_weighted if layer_weighted is not None else getattr(config, "layer_weighted", False)
    if not want:
        return Wav2Vec2ForCTC.from_pretrained(source, **kwargs)
    model = LayerWeightedCTC.from_pretrained(source, **kwargs)
    if not getattr(config, "layer_weighted", False):
        with torch.no_grad():
            model.lm_head_mix.copy_(LayerWeightedCTC.initial_mix(model.config, layer_init))
    model.config.layer_weighted = True
    return model
