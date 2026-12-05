// Classify actual server processes, not launch commands that mention a model.
//
// Returns 'llm' | 'systemone' | 'ocr' | 'vision', or null when the process
// is not one of ours. In particular the presence-voice systemd unit
// (`presence-voice.service`) runs its own `llama-server` sidecar for Qwen3-TTS
// on :8081 — it must never be mistaken for our :1234 text slot.
export function isVoiceSidecarArgv(argv){
  // Qwen3-TTS sidecar markers (see /workspace/voice/src/engines/qwen_server.zig):
  //   /usr/bin/llama-server -m /workspace/models/qwen3-tts/... --mmproj ...
  //   --tts-lang en --port 8081 --n-gpu-layers 0 -c 4096 -np 2
  // (CPU sidecars are prefixed with `env CUDA_VISIBLE_DEVICES=`.)
  for(const a of argv){
    const low=String(a).toLowerCase();
    if(low.includes('qwen3-tts')||low.includes('qwen-tts'))return true;
    if(a==='--tts-lang')return true;
    if(a==='/workspace/models/qwen3-tts'||String(a).startsWith('/workspace/models/qwen3-tts/'))return true;
    if(a==='8081'||a==='--port=8081'||a.includes(':8081'))return true;
  }
  const eq=argv.find(a=>typeof a==='string'&&a.startsWith('--port='));
  if(eq&&eq.split('=')[1]==='8081')return true;
  const i=argv.indexOf('--port');
  if(i>=0&&argv[i+1]==='8081')return true;
  return false;
}
export function processSlot(comm,argv){
  if(comm==='paddle-ocr')return 'ocr';
  if(['h2o-serve','vllm','laya-serve'].includes(comm))return 'systemone';
  if(argv.some(a=>a==='h2o_lightning_shim'||a.split('/').pop()==='h2o_lightning_shim.py'))return 'systemone';
  // tf-serve is bin/tf-serve, a symlink to tensorfold-native, so comm is the
  // symlink's name rather than the comm-truncated "tensorfold-nati".
  if(!['llama-server','ninfer-serve','strata-serve','tf-serve','tf-serve-129','fireworks-serve','sglang-serve','qwengine-serve'].includes(comm))return null;
  // No cmdline (zombie / already reaped) — cannot classify, never treat as ours.
  // A defunct `llama-server` child of `voice serve --http` shows up here via
  // pgrep; it cannot be killed and would wedge `kill` in its wait + SIGKILL loop.
  if(!argv.length)return null;
  // presence-voice Qwen3-TTS sidecar — never ours, even if ports ever overlap.
  if(isVoiceSidecarArgv(argv))return null;
  const eqArg=argv.find(a=>typeof a==='string'&&a.startsWith('--port='));
  const port=eqArg?eqArg.split('=')[1]:(argv.includes('--port')?argv[argv.indexOf('--port')+1]:undefined);
  if(port==='1246')return 'vision';
  if(port==='1237'||argv.some(a=>a.includes('h2o-lightning-4b')))return 'systemone';
  if(port==='1234'||port==='1239'||port===undefined)return 'llm';
  // Any other explicit port (notably presence-voice :8081, or llama-server's
  // :8080 default) is foreign — ignore rather than lumping into 'llm'.
  return null;
}
