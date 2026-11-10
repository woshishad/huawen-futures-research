"""Independent wrapper for the ten-lot portfolio replay."""
from common52 import *
from portfolio52 import independent_replay,ledger52

def replay(scores,books,obs,policy,ex,cost):
    trades,audit,accepted=independent_replay(scores,books,obs,policy,ex,cost)
    daily,curve,dd=ledger52(trades,books,sorted(scores.trade_date.unique()),'base')
    return trades,audit,accepted,daily,curve,dd
