"""Official OGBench Oracle dataset IDs supported by the launcher and learner."""

TASKS = {
    'antmaze': 'antmaze-giant-navigate-oraclerep-v0',
    'humanoidmaze': 'humanoidmaze-medium-navigate-oraclerep-v0',
}


def format_rates(metrics):
    """CsvLogger adds a numeric step field. Only success metrics are rates."""
    return ' '.join(f'{key.split("/")[-1]}={value:.2%}' for key, value in metrics.items() if key.endswith('_success'))
