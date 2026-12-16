from oracle_tasks import DYNAMICS

from agents.crl import CRLAgent
from agents.dynamics import PredictiveFQL
from agents.gcbc import GCBCAgent
from agents.gciql import GCIQLAgent
from agents.gcivl import GCIVLAgent
from agents.hiql import HIQLAgent
from agents.qrl import QRLAgent
from agents.sac import SACAgent

from agents.lac import LAC
from agents.pac_fql import PACFQL
from agents.pac_fql_4 import PACFQL4
from agents.scaling_crl import ScalingCRL

agents = dict(
    scaling_crl=ScalingCRL,
    lac=LAC,
    pac_fql=PACFQL,
    pac_fql_4=PACFQL4,
    crl=CRLAgent,
    gcbc=GCBCAgent,
    gciql=GCIQLAgent,
    gcivl=GCIVLAgent,
    hiql=HIQLAgent,
    qrl=QRLAgent,
    sac=SACAgent,
)

agents.update(dict.fromkeys(DYNAMICS, PredictiveFQL))
