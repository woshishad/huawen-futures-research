"""Portfolio adapter for open-ended v53 resolvers, with v52 ledger semantics."""
from common53 import *
from portfolio52 import replay as portfolio_replay,ledger52,stats52,typed
from execution53 import resolve_open
from reference53 import one_open

def primary_replay(scores,books,obs,policy,ex,cost):
    monitors=[];events=[]
    def resolver(row,arrays,side,p,observations,ex,cost):
        q=resolve_open(row,arrays,side,p,observations,ex,cost)
        if q.get('filled'):
            monitors.append(dict(decision_ns=int(row.ts_ns),**q.get('monitor',{})))
            events.extend(dict(decision_ns=int(row.ts_ns),**v) for v in q.get('events',[]))
        return q
    trades,audit,accepted=portfolio_replay(scores,books,obs,policy,ex,cost,resolver)
    return trades,audit,accepted,pd.DataFrame(monitors),pd.DataFrame(events)

def independent_replay(scores,books,obs,policy,ex,cost):
    def resolver(row,arrays,side,p,observations,ex,cost):
        return one_open(row,books[row.session_id],observations,side,p,ex,cost)
    return portfolio_replay(scores,books,obs,policy,ex,cost,resolver)
