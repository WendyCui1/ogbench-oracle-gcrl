"""Official OGBench Oracle dataset IDs supported by the launcher and learner."""

TASKS = {
    'antmaze': 'antmaze-giant-navigate-oraclerep-v0',
    'humanoidmaze': 'humanoidmaze-medium-navigate-oraclerep-v0',
}


def format_rates(metrics):
    """CsvLogger adds a numeric step field. Only success metrics are rates."""
    return ' '.join(f'{key.split("/")[-1]}={value:.2%}' for key, value in metrics.items() if key.endswith('_success'))


# The two diagram layouts share each head/horizon pair. Each head fills eight GPUs across both mazes.
DYNAMICS_HEADS = {'q': 1, 'c51': 51, 'c201': 201}
DYNAMICS = {
    f'{layout}_{head}{"" if head == "q" else "_"}{horizon}': (layout, atoms, horizon)
    for head, atoms in DYNAMICS_HEADS.items()
    for layout in ('shared', 'state')
    for horizon in (1, 4)
}


# Explicitly separate the two-environment ablations from the existing maze matrix.
ABLATION_TASKS = {
    'humanoidmaze': TASKS['humanoidmaze'],
    'puzzle': 'puzzle-3x3-play-oraclerep-v0',
}
ABLATIONS = tuple(f'e{i}' for i in range(8))
