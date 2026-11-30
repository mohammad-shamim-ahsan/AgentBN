import json
from pathlib import Path
from copy import deepcopy

from config.settings import (
    BENCHMARK,
    TARGET_NODE,
    STATE_MAPPING,
    GROUND_TRUTH_BN_FILE,
    FLAWED_BN_FILE,
)

# False: preview changes; True: apply changes
APPLY_CHANGES = True


def rename_bn(bn):
    updated = deepcopy(bn)
    nodes = {node['name']: node for node in updated['nodes']}

    for name, mapping in STATE_MAPPING.items():
        if name not in nodes:
            raise ValueError(f'Unknown node: {name}')
        states = nodes[name]['states']
        unknown = set(mapping) - set(states)
        if unknown:
            if set(mapping.values()).issubset(states) and not (set(mapping) & set(states)):
                continue  # Already renamed
            raise ValueError(f'{name}: unknown source states {unknown}')
        renamed = [mapping.get(state, state) for state in states]
        if len(set(renamed)) != len(renamed):
            raise ValueError(f'{name}: duplicate state labels')
        nodes[name]['states'] = renamed

    for node in updated['nodes']:
        parent_orders = node.get('cpt', {}).get('parent_state_order', {})
        for parent, states in parent_orders.items():
            mapping = STATE_MAPPING.get(parent, {})
            parent_orders[parent] = [mapping.get(state, state) for state in states]
            if set(parent_orders[parent]) != set(nodes[parent]['states']) or len(parent_orders[parent]) != len(nodes[parent]['states']):
                raise ValueError(f"{node['name']}: inconsistent states for parent {parent}")

    return updated


def verify_bn(original, updated):
    restored = deepcopy(updated)
    for old, new in zip(original['nodes'], restored['nodes']):
        new['states'] = deepcopy(old['states'])
        if 'parent_state_order' in old.get('cpt', {}):
            new['cpt']['parent_state_order'] = deepcopy(old['cpt']['parent_state_order'])
    if restored != original:
        raise ValueError('Unexpected BN modification detected.')


def main():
    print(f'BENCHMARK = {BENCHMARK!r}')
    print(f'TARGET_NODE = {TARGET_NODE!r}')
    print(f'STATE_MAPPING = {STATE_MAPPING}')
    print('MODE:', 'APPLY CHANGES' if APPLY_CHANGES else 'DRY RUN')

    if not STATE_MAPPING:
        print('No state renaming configured.')
        return
    if set(STATE_MAPPING) != {TARGET_NODE}:
        raise ValueError('STATE_MAPPING must contain only the primary target.')

    # Validate both networks before writing either one.
    pending = []
    for path in map(Path, [GROUND_TRUTH_BN_FILE, FLAWED_BN_FILE]):
        original = json.loads(path.read_text(encoding='utf-8'))
        updated = rename_bn(original)
        verify_bn(original, updated)
        if original == updated:
            print(f'[UNCHANGED] {path}')
        else:
            pending.append((path, updated))

    for path, updated in pending:
        if APPLY_CHANGES:
            backup = path.with_name(path.name + '.bak')
            if not backup.exists():
                backup.write_bytes(path.read_bytes())
            path.write_text(json.dumps(updated, indent=2) + '\n', encoding='utf-8')
        status = 'UPDATED' if APPLY_CHANGES else 'WOULD UPDATE'
        print(f'[{status}] {path}')

    print('\nState renaming completed.')


if __name__ == '__main__':
    main()
