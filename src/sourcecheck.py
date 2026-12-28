import sys, hashlib, numpy as np
from pathlib import Path
from types import SimpleNamespace as NS
from common import MAIN, sha, save
base=MAIN/'runtime/isaac04/sim'
root=base/'src/maniparena_sim'
paths=[root/'terms/terminations.py', root/'embodiment/robots/bimanual.py',root/'environment/scene_builder.py',root/'policy/robot_policy.py',base/'configs/eval/robot.yaml']+[root/f'task/builders/{name}_builder.py' for name in ['sort_blocks','fruits_to_basket','buttons_contact']]
save('source_hashes.json',{str(p.relative_to(base)):sha(p) for p in paths})
source=paths[0].read_text(encoding='utf-8')
excerpt = '\n'.join(source.splitlines()[17:100])
digest = hashlib.sha256(excerpt.encode('utf-8')).hexdigest()
print('excerpt_sha256', digest)
if digest != '2edf092f58c4b2f46d2c0b461b3d8f3a555b6d7c63994138fd5a50ad27bb9e76':
    raise ValueError('Confirm pinned source revision before running')
# Only the numeric operations used by these three success functions.
torch = NS(bool=bool, abs=np.abs, any=np.any,
           zeros=lambda n, **kw: np.zeros(n, bool),
           ones=lambda n, **kw: np.ones(n, bool),
           norm=lambda x, dim: np.linalg.norm(x, axis=dim),
           amax=lambda x, dim: np.amax(x, axis=dim),
           all=lambda x, dim: np.all(x, axis=dim))
exec('from __future__ import annotations\n' + excerpt)
def obj(p=(0., 0., 0.), v=0.):
    return NS(data=NS(root_pos_w=np.array([p]), root_lin_vel_w=np.array([[v, 0., 0.]])))
def env():
    return NS(num_envs=1, device='cpu', episode_length_buf=np.array([1]),
              reset_buf=np.array([0]), scene=type('Scene', (dict,), {'env_origins': np.zeros((1,3))})())
e = env()
names = [NS(name=s) for s in 'abc']
dests = [NS(name=s) for s in 'xyz']
for c in names+dests:
    e.scene[c.name] = obj()
def blocks(x, v):
    e.scene['a'] = obj((x, 0., 0.), v)
    return bool(all_objects_on_destinations(e, names, dests, .08, .12, .04, .5)[0])
assert blocks(.079, .49) and not blocks(.080, .49) and not blocks(.079, .50)
def fruit(x, bread_x):
    e.scene['a'] = obj((x, 0., 0.))
    e.scene['bread'] = obj((bread_x, 0., 0.))
    return bool(all_objects_in_basket(e, names, dests[0], .14, .14, .12, .5)[0])
assert fruit(.139, 0.) and fruit(.139, 1.) and not fruit(.14, 0.)
def press(order, force=1.1):
    e = env()
    result = []
    for hits in order:
        for c in names:
            f = force if c.name in hits else 0.
            e.scene[c.name] = NS(data=NS(force_matrix_w=np.array([[[[f, 0., 0.]]]])))
        result.append(bool(contacts_all_buttons_once(e, names, 1.)[0]))
    return result
assert press('abc') == press('cba') == [False, False, True]
assert press(['abc']) == [True] and press('aba')[-1] is False
assert press('abc', 1.)[-1] is False
results={'blocks':[blocks(.079,.49),blocks(.080,.49),blocks(.079,.50)],'fruit':[fruit(.139,0.),fruit(.139,1.),fruit(.14,0.)],'press':[press('abc'),press('cba'),press(['abc']),press('aba'),press('abc',1.)]}
save('rules_check.json', results)
print(results)
print('all checks passed')
