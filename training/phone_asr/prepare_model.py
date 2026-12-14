"""Validate a completed Kaggle run and make a model-only export."""
import argparse
import hashlib
import json
import math
import shutil
from pathlib import Path

REVISIONS = {
    'small':'88c9efdafe6e60e71be0c8c66840db676a255fe8',
    'turbo':'88bbcb59a5a37b4f73a394e431028691ab436b8a',
}
TRAIN='bcdf7288ddbe5b7dda3d0f2276319b84a1ab8e910ee5bb1264c8171e8878c185'
VAL='ed4d93b3bd2488f19f63a2365bf999f85bf44b27d947ea9385d84d7802438df3'

def read(path):
    return json.loads(path.read_text(encoding='utf-8'))

def prepare(kind, result, output):
    meta = read(result/'run.json')
    stats = read(result/'summary.json')
    base = f'LocalDoc/azerbaijani-whisper-{kind}'
    assert meta['model_id']==base and meta['revision']==REVISIONS[kind]
    assert meta['smoke'] is False and meta['best_epoch'] > 0 and meta['beams']==5
    assert meta['train_sha256']==TRAIN and meta['val_sha256']==VAL
    if kind=='small':
        assert meta['parameters']['total']==241734912 and meta['parameters']['frozen']==0
        assert meta['train_clips']==392 and meta['val_clips']==42
        assert all(math.isfinite(v) and v>0 for v in meta['weight_update_max_abs'].values())
        method='Supervised full fine-tuning with trainable encoder and decoder'
    else:
        assert meta['optimizer_updates']>0
        method='LoRA fine-tuning, merged into the Whisper base model'
    for key in ('base','finetuned'):
        assert stats[key]['ref_words']==1728
        assert all(math.isfinite(stats[key][m]) and stats[key][m]>=0 for m in ('wer','cer'))
    merged=result/'merged'
    assert read(merged/'config.json')['model_type']=='whisper'
    allowed={'model.safetensors','config.json','generation_config.json','processor_config.json','preprocessor_config.json','tokenizer.json','tokenizer_config.json','special_tokens_map.json','added_tokens.json','vocab.json','merges.txt','normalizer.json'}
    model=merged/'model.safetensors'
    assert model.is_file() and model.stat().st_size>400_000_000
    output.mkdir(parents=True)
    for file in merged.iterdir():
        if file.name in allowed and file.is_file():
            shutil.copy2(file,output/file.name)
    from transformers import WhisperProcessor, WhisperForConditionalGeneration
    import torch
    WhisperProcessor.from_pretrained(output,local_files_only=True)
    m=WhisperForConditionalGeneration.from_pretrained(output,local_files_only=True,dtype=torch.float16)
    assert m.num_parameters()>200_000_000
    del m
    digest=hashlib.file_digest((output/'model.safetensors').open('rb'),'sha256').hexdigest()
    card=f'---\nlanguage: az\nlibrary_name: transformers\npipeline_tag: automatic-speech-recognition\nbase_model: {base}\n---\n# Azerbaijani phone ASR — Whisper {kind}\n\n{method}.\n\n- Pinned base revision: `{REVISIONS[kind]}`\n- Train: 392 clips, validation: 42 clips, held-out test: 46 clips from 7 separate calls.\n- Seed: 42. Beam size: 5.\n- Test reference words: 1728.\n- Checkpoint selected by validation WER at epoch {meta["best_epoch"]}.\n\n| System | WER | CER |\n|---|---:|---:|\n'
    for system in ('base','finetuned'):
        card+=f'| {system} | {stats[system]["wer"]:.2%} | {stats[system]["cer"]:.2%} |\n'
    card+=f'\nThe test set is small and metrics should be interpreted with uncertainty.\n\nWeights SHA-256: `{digest}`\n\nThe repository contains model and tokenizer files only. Call recordings and transcriptions are excluded.\n'
    (output/'README.md').write_text(card,encoding='utf-8')
    metrics = {
        'base_revision': meta['revision'], 'train_clips': 392,
        'val_clips': 42, 'test_clips': 46, 'test_calls': 7,
        'reference_words': 1728, 'beams': 5, 'seed': 42,
        'best_epoch': meta['best_epoch'],
        'scores': {name: {key: stats[name][key] for key in ('wer', 'cer', 'wer_ci', 'cer_ci')}
                   for name in ('base', 'finetuned')},
    }
    (output/'metrics.json').write_text(json.dumps(metrics, indent=2), encoding='utf-8')
    print('Verified export:',output,digest)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('kind',choices=REVISIONS)
    p.add_argument('result',type=Path)
    p.add_argument('output',type=Path)
    args=p.parse_args()
    prepare(args.kind,args.result,args.output)
