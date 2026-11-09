"""从S0b账本哈希的只读快照恢复父观测/reset函数，不把脏工作树当父版。"""
import ast
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

PARENT = Path('/personal_fast_storage/badminton/results/queues/pipeline_v4_s0b_20261108')
TASK = 'source/badmintonlab_game/badmintonlab_game/tasks/manager_based/badmintonlab_game/'


def parent_functions():
    from badmintonlab_game.tasks.manager_based.badmintonlab_game import pipeline_terms, ground_command_terms
    state=json.loads((PARENT/'state.json').read_text())
    hashes={}
    parsed={}
    for name in ('pipeline_terms.py','ground_command_terms.py','pipeline_env.py','pipeline_cfg.py',
                 'ground_command_env.py','ground_command_policy.py','player_cfg.py','pipeline_spec.py'):
        relative=TASK+name
        path=PARENT/'source_snapshot'/relative
        hashes[relative]=hashlib.sha256(path.read_bytes()).hexdigest()
        if hashes[relative]!=state['source_sha256'][relative]:raise RuntimeError('父源码snapshot不符合账本:'+name)
        parsed[name]=ast.parse(path.read_text())
    def install(tree, name, namespace):
        fn=next(node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name==name)
        exec(compile(ast.Module(body=[fn],type_ignores=[]),'<S0b_sha256_snapshot>','exec'),namespace)
        return namespace[name]
    base_namespace=vars(ground_command_terms).copy()
    for name in ('reset_standing','actor_raw'):
        install(parsed['ground_command_terms.py'],name,base_namespace)
    namespace=vars(pipeline_terms).copy()
    namespace['base']=SimpleNamespace(**base_namespace)
    for name in ('reset_standing','actor_observation','critic_observation'):
        install(parsed['pipeline_terms.py'],name,namespace)
    # 当前观测实现必须AST逐字同义；reset则由下方真实父函数对照。
    for filename,module,names in [('pipeline_terms.py',pipeline_terms,('actor_observation','critic_observation')),
                                 ('ground_command_terms.py',ground_command_terms,('actor_raw',))]:
        current=ast.parse(Path(module.__file__).read_text())
        for name in names:
            old=next(n for n in parsed[filename].body if isinstance(n,ast.FunctionDef) and n.name==name)
            new=next(n for n in current.body if isinstance(n,ast.FunctionDef) and n.name==name)
            if ast.dump(old,include_attributes=False)!=ast.dump(new,include_attributes=False):
                raise RuntimeError('父观测函数语义变化:'+filename+':'+name)
    return namespace,hashes
