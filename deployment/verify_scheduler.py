"""Regression checks using a known, consistently tracked constant-velocity path."""
import json
from pathlib import Path
import numpy as np
from timed_actions import TimedActionQueue

queue=TimedActionQueue()
actions=np.zeros((16,7));actions[:,0]=.001;actions[:,6]=1
events=[(i*8/24+.32,i*8/24) for i in range(15)]
index=0;started=False;missing=0;offers=[];targets=0
for tick in range(120):
    now=tick/24
    target=queue.due(now)
    if target:
        started=True;targets+=1
        np.testing.assert_allclose(target.pose[0],.35+.024*target.deadline,atol=1e-9)
    elif started:
        missing+=1
    while index<len(events) and events[index][0]<=now:
        _,obs=events[index]
        state=np.r_[.35+.024*obs,0,.5,1,0,0,0,1,0,.08,.001,0,0,0,0,0,0]
        result=queue.offer(state,actions,obs,now)
        assert result["accepted"],result
        offers.append(result);index+=1
assert missing==0,missing
assert queue.offer(state,actions,obs,now)["reason"]=="out_of_order"
expired=TimedActionQueue().offer(state,actions,0,1)
assert expired["reason"]=="expired_horizon"
out=dict(consistent_trajectory_chunks=len(offers),targets_checked=targets,missing_ticks_after_start=missing,out_of_order_rejected=True,expired_horizon_rejected=True,simulation=True,robot_commands_sent=0)
Path("/home/hs/Documents/Codex/2026-11-26/wo/outputs/scheduler-verification.json").write_text(json.dumps(out,indent=2))
print(out)
