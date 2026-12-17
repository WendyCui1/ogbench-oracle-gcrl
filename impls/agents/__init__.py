from oracle_tasks import ABLATIONS, DYNAMICS

from agents.ablations import AblationAgent
from agents.crl import CRLAgent
from agents.dynamics import PredictiveFQL
from agents.gcbc import GCBCAgent
from agents.gciql import GCIQLAgent
from agents.gcivl import GCIVLAgent
from agents.hiql import HIQLAgent
from agents.lac import LAC
from agents.pac_fql import PACFQL
from agents.pac_fql_4 import PACFQL4
from agents.qrl import QRLAgent
from agents.sac import SACAgent
from agents.scaling_crl import ScalingCRL

agents = {
    'scaling_crl': ScalingCRL,
    'lac': LAC,
    'pac_fql': PACFQL,
    'pac_fql_4': PACFQL4,
    'crl': CRLAgent,
    'gcbc': GCBCAgent,
    'gciql': GCIQLAgent,
    'gcivl': GCIVLAgent,
    'hiql': HIQLAgent,
    'qrl': QRLAgent,
    'sac': SACAgent,
}

agents.update(dict.fromkeys(DYNAMICS, PredictiveFQL))
agents.update(dict.fromkeys(ABLATIONS, AblationAgent))
