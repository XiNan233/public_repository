"""Frozen image, audio-decoding and text feature transformations."""
import io
import math
import warnings
from pathlib import Path
import numpy as np

def _device(name: str):
    import torch
    if name.startswith('cuda') and (not torch.cuda.is_available()):
        raise RuntimeError('CUDA was requested for feature extraction but is unavailable')
    return torch.device(name)


def _normalize_rows(array: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(array, axis=1, keepdims=True)
    return (array / np.maximum(norms, 1e-12)).astype('float32')


def _decode_esc50_waveform(payload: bytes, target_rate: int=16000) -> np.ndarray:
    from scipy.io import wavfile
    from scipy.io.wavfile import WavFileWarning
    from scipy.signal import resample_poly
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', WavFileWarning)
        sampling_rate, waveform = wavfile.read(io.BytesIO(payload))
    waveform = np.asarray(waveform)
    if np.issubdtype(waveform.dtype, np.integer):
        info = np.iinfo(waveform.dtype)
        if np.issubdtype(waveform.dtype, np.unsignedinteger):
            midpoint = (info.max + 1) / 2
            waveform = (waveform.astype('float32') - midpoint) / midpoint
        else:
            waveform = waveform.astype('float32') / float(max(abs(info.min), info.max))
    else:
        waveform = waveform.astype('float32', copy=False)
    if waveform.ndim == 2:
        waveform = waveform.mean(axis=1)
    elif waveform.ndim != 1:
        raise RuntimeError(f'Unexpected ESC-50 waveform shape: {waveform.shape}')
    if sampling_rate != target_rate:
        divisor = math.gcd(int(sampling_rate), int(target_rate))
        waveform = resample_poly(waveform, int(target_rate) // divisor, int(sampling_rate) // divisor).astype('float32')
    if waveform.size == 0 or not np.isfinite(waveform).all():
        raise RuntimeError('ESC-50 waveform is empty or non-finite')
    return np.array(waveform, dtype='float32', order='C', copy=True)


def _encode_images(dataset, model_source: str | Path, device_name: str, batch_size: int) -> tuple[np.ndarray, np.ndarray]:
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoImageProcessor, AutoModel
    device = _device(device_name)
    processor = AutoImageProcessor.from_pretrained(model_source, local_files_only=True)
    model = AutoModel.from_pretrained(model_source, local_files_only=True).to(device).eval()

    def collate(batch):
        images, labels = zip(*batch)
        return (list(images), np.asarray(labels, dtype='int64'))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0, collate_fn=collate)
    features: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    with torch.inference_mode():
        for index, (images, batch_labels) in enumerate(loader, start=1):
            inputs = processor(images=images, return_tensors='pt')
            inputs = {key: value.to(device) for key, value in inputs.items()}
            output = model(**inputs)
            pooled = getattr(output, 'pooler_output', None)
            if pooled is None:
                pooled = output.last_hidden_state[:, 0]
            features.append(pooled.float().cpu().numpy())
            labels.append(batch_labels)
            if index % 20 == 0:
                print(f'  image batches complete: {index}/{len(loader)}', flush=True)
    del model
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    return (_normalize_rows(np.concatenate(features)), np.concatenate(labels))


def _encode_texts(texts: list[str], model_source: str | Path, device_name: str, batch_size: int) -> np.ndarray:
    import torch
    from transformers import AutoModel, AutoTokenizer
    device = _device(device_name)
    tokenizer = AutoTokenizer.from_pretrained(model_source, local_files_only=True)
    model = AutoModel.from_pretrained(model_source, local_files_only=True).to(device).eval()
    rows: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            inputs = tokenizer(texts[start:start + batch_size], padding=True, truncation=True, max_length=256, return_tensors='pt')
            inputs = {key: value.to(device) for key, value in inputs.items()}
            encoded = model(**inputs).last_hidden_state
            mask = inputs['attention_mask'].unsqueeze(-1).to(encoded.dtype)
            pooled = (encoded * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
            rows.append(pooled.float().cpu().numpy())
            if (start // batch_size + 1) % 20 == 0:
                print(f'  text documents complete: {min(start + batch_size, len(texts))}/{len(texts)}', flush=True)
    del model
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    return _normalize_rows(np.concatenate(rows))
