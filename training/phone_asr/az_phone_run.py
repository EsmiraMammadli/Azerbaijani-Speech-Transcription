import os,subprocess,sys,json,tempfile
from pathlib import Path
root=Path(__file__).resolve().parent
out=Path('/kaggle/working')
tmp=Path(tempfile.mkdtemp(prefix='az-asr-'))
os.chdir(tmp)
os.environ.update(HF_HUB_DISABLE_TELEMETRY='1',TOKENIZERS_PARALLELISM='false',WANDB_DISABLED='true',CUDA_VISIBLE_DEVICES=sys.argv[2],USE_TF='0',USE_FLAX='0',OMP_NUM_THREADS='1')
def run(*args):
    subprocess.run([sys.executable,'-u',*args],check=True)
run('-c','import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))')

common=['--train',root/'train.csv','--val',root/'val.csv','--audio-root',root]
for name in [sys.argv[1]]:
    model=tmp/'models'/name
    if name=='small':
        run(root/'finetune_whisper_small_full.py',*common,'--batch','2','--accum','8','--out',model)
    else:
        run(root/'finetune_whisper.py',*common,'--run',name,'--revision','88bbcb59a5a37b4f73a394e431028691ab436b8a')
    meta=json.loads((model/'run.json').read_text())
    assert not meta['smoke'] and meta['best_epoch']
    target=out/name
    target.mkdir()
    import shutil
    for item in ('merged','best_adapter'):
        if (model/item).exists(): shutil.copytree(model/item,target/item)
    shutil.copy2(model/'run.json',target)
    run(root/'evaluate_wer_cer.py','--test',root/'test.csv','--audio-root',root,'--lexicon',root/'domain_terms.lex','--run-dir',model,'--out',tmp/name)
    scores=json.loads((tmp/name/'summary.json').read_text())
    assert scores['finetuned']['ref_words']==1728
    for key in ('summary.json','report.md'): shutil.copy2(tmp/name/key,target)
    print(name,scores['finetuned']['wer'],scores['finetuned']['cer'],flush=True)
