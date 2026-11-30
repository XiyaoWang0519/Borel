import numpy as np
from train.history_rollout import MatchEventStore,SequenceRolloutBuffer,HIDDEN_DIM,compute_gae


def test_training_batch_keeps_previous_rounds_but_excludes_future_suffix():
    store=MatchEventStore();stream=store.stream(0,0);token=np.zeros(186,np.uint8);token[0]=token[158]=1
    for k in [0,0,0,0,1,1]:stream.append_token(token,k,3)
    b=SequenceRolloutBuffer()
    def add(k,prefix):
        b.add_step(keep=np.array([True]),env_id=np.array([0]),match_id=np.array([0]),
            round_index=np.array([k]),seat=np.array([0]),phase=np.array([3]),obs=np.zeros((1,1849),np.uint8),
            hidden=np.zeros((1,HIDDEN_DIM),np.uint8),cand=np.zeros((1,154),np.uint8),offsets=np.array([0,1]),
            chosen=np.array([0]),logp=np.array([0.]),prefix=np.array([prefix]),version=1)
    add(0,2);b.finish_round(0,0,0,[1,-1,1,-1]);add(1,5)
    batch=b.training_batch(np.array([1]),store,'cpu',fields=(),length_groups=2,width=32)
    assert batch.inputs.prefix.tolist()==[5]
    assert batch.inputs.streams.rounds.tolist()==[[0,0,0,0,1]]
    assert batch.inputs.streams.lengths.tolist()==[5]


def test_round_boundary_blocks_later_reward_credit():
    values=np.zeros((1,4));rewards=np.array([[0.,1.,0.,100.]])
    done=np.array([[False,True,False,True]]);mask=np.ones((1,4),bool)
    advantages,_=compute_gae(values,rewards,done,1.,.95,mask=mask)
    assert np.isclose(advantages[0,0],.95) and advantages[0,1]==1
    assert advantages[0,3]==100


