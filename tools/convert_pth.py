"""tools/convert_pth.py — 把 propoesd2nd.py 保存的 actor 权重（*_actor.pth）转成 numpy 的 .npz，测试平台只用 numpy 推理。
不需要 torch：用受限的 unpickler 只读张量（不执行文件里的任意代码）。
用法: python3 tools/convert_pth.py 35Combined_ppo_episode_35000_actor.pth models/actor_snr35.npz
      python3 tools/convert_pth.py --zip 6_Combined_ppo_episode_final_critic_pth_261022.zip --out models   (一次转换 zip 里全部 actor)
用 propoesd2nd_tau.py 训练的新模型：加 --meta 指向训练目录里的 model_meta.json（或直接写 --tau true --reward latency_aware），
测试平台会按模型训练时的状态定义计算 τ：
      python3 tools/convert_pth.py results/Proposed2nd_tautrue_latency_aware/SNR_35/Combined_ppo_episode_final_actor.pth \
              models_tautrue/actor_snr35.npz --meta results/Proposed2nd_tautrue_latency_aware/SNR_35/model_meta.json"""
import argparse, collections, io, os, pickle, re, sys, zipfile
import numpy as np

DT = {'FloatStorage': np.float32, 'DoubleStorage': np.float64, 'HalfStorage': np.float16, 'LongStorage': np.int64, 'IntStorage': np.int32}
EXPECTED = {'base.0.weight': (128, 2), 'base.0.bias': (128,), 'base.2.weight': (256, 128), 'base.2.bias': (256,),
            'quality_head.0.weight': (128, 256), 'quality_head.0.bias': (128,), 'quality_head.2.weight': (20, 128), 'quality_head.2.bias': (20,),
            'speed_head.0.weight': (64, 256), 'speed_head.0.bias': (64,), 'speed_head.2.weight': (3, 64), 'speed_head.2.bias': (3,),
            'skip_head.0.weight': (64, 256), 'skip_head.0.bias': (64,), 'skip_head.2.weight': (2, 64), 'skip_head.2.bias': (2,)}


def load_state_dict(pth_bytes):
    zf = zipfile.ZipFile(io.BytesIO(pth_bytes))
    pkl = [n for n in zf.namelist() if n.endswith('data.pkl')][0]
    prefix = pkl[:-len('data.pkl')]

    class U(pickle.Unpickler):
        def find_class(self, mod, name):
            if (mod, name) == ('torch._utils', '_rebuild_tensor_v2'):
                def rebuild(storage, offset, size, stride, *args):
                    it = storage.itemsize
                    return np.lib.stride_tricks.as_strided(storage[offset:], shape=tuple(size), strides=tuple(s * it for s in stride)).copy()
                return rebuild
            if mod == 'torch' and name in DT:
                return DT[name]
            if (mod, name) == ('collections', 'OrderedDict'):
                return collections.OrderedDict
            raise pickle.UnpicklingError(f'blocked: {mod}.{name}')

        def persistent_load(self, pid):
            _, dtype, key, _loc, _numel = pid
            return np.frombuffer(zf.read(prefix + 'data/' + key), dtype=dtype)
    return U(io.BytesIO(zf.read(pkl))).load()


def convert(pth_bytes, out_path, tau_state='code', reward_mode='original'):
    sd = load_state_dict(pth_bytes)
    for k, shape in EXPECTED.items():
        if k not in sd or tuple(sd[k].shape) != shape:
            raise ValueError(f'{k}: expected {shape}, got {None if k not in sd else sd[k].shape} — not an ActorNetworkCombined state_dict')
    assert tau_state in ('code', 'true') and reward_mode in ('original', 'latency_aware'), (tau_state, reward_mode)
    os.makedirs(os.path.dirname(out_path) or '.', exist_ok=True)
    np.savez(out_path, **{k: np.asarray(sd[k], np.float32) for k in EXPECTED},
             __tau_state__=np.array(tau_state), __reward_mode__=np.array(reward_mode))
    return out_path


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('pth', nargs='?'); ap.add_argument('out', nargs='?')
    ap.add_argument('--zip'); ap.add_argument('--out_dir', '--out', dest='out_dir', default='models')
    ap.add_argument('--meta', default=None, help='propoesd2nd_tau.py 写的 model_meta.json')
    ap.add_argument('--tau', default=None, choices=['code', 'true']); ap.add_argument('--reward', default=None, choices=['original', 'latency_aware'])
    a = ap.parse_args()
    import json
    meta = json.load(open(a.meta)) if a.meta else {}
    tau_state = a.tau or meta.get('tau_state', 'code'); reward_mode = a.reward or meta.get('reward_mode', 'original')
    print(f'state tau = {tau_state}, reward = {reward_mode}')
    if a.zip:
        z = zipfile.ZipFile(a.zip); os.makedirs(a.out_dir, exist_ok=True)
        for n in z.namelist():
            m = re.match(r'(\d+)Combined_ppo_episode_(\w+)_actor\.pth$', os.path.basename(n))
            if m:
                out = os.path.join(a.out_dir, f'actor_snr{m.group(1)}.npz')
                convert(z.read(n), out, tau_state, reward_mode); print(f'{n} -> {out}  (episode {m.group(2)})')
    elif a.pth and a.out:
        print('saved', convert(open(a.pth, 'rb').read(), a.out, tau_state, reward_mode))
    else:
        ap.error('give <pth> <out.npz> or --zip <zip>')
