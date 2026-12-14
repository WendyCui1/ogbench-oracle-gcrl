"""Four-step ablation. The training code and all other settings are shared."""

from agents.pac_fql import PACFQL
from agents.pac_fql import get_config as baseline


class PACFQL4(PACFQL):
    """The dataset supplies the four-step reward, discount and successor."""


def get_config():
    config = baseline()
    config.agent_name = 'pac_fql_4'
    config.horizon = 4
    return config
