import numpy as np
import pytest
from B.q2.core import ContinuousSignal, causal_flow, detect
from B.q2.delay import score_curve
from B.q2.common import config


def test_units_and_exact_continuous_integrals():
    t=np.arange(0,2.01,0.5)
    oxygen=ContinuousSignal(t,4*t,np.zeros(len(t),bool),2,cumulative=True)
    gas=ContinuousSignal(t,np.full(len(t),3.),np.zeros(len(t),bool),2)
    assert np.allclose(oxygen(np.array([0.13,0.87]),1),4)
    assert gas.integral(np.array([2.]))[0]==pytest.approx(6)
    assert np.isnan(gas(np.array([-0.1,2.1]))).all()


def test_long_gap_invalidates_total_but_not_later_local_signal():
    t=np.arange(0,20,0.5);y=np.full(len(t),3.)
    bad=np.zeros(len(t),bool);bad[10:20]=True
    signal=ContinuousSignal(t,y,bad,2)
    assert np.isnan(signal(np.array([6.]))[0])
    assert signal(np.array([15.]))[0]==pytest.approx(3)
    assert np.isnan(signal.integral(np.array([15.]))[0])


def test_reset_does_not_invent_cumulative_offset():
    t=np.arange(0,20,0.5);q=4*t;q[20:]-=20
    with pytest.raises(ValueError,match="rollback/reset"):
        ContinuousSignal(t,q,np.zeros(len(t),bool),2,cumulative=True)


def test_future_changes_cannot_change_causal_flow():
    t=np.arange(0,100,0.5);oxygen=4*t
    before,start=causal_flow(t,oxygen,8)
    oxygen[100:]+=10000
    after,_=causal_flow(t,oxygen,8)
    assert np.array_equal(before[:100],after[:100],equal_nan=True)
    assert np.isnan(before[:16]).all()
    assert np.allclose(before[16:],4)
    assert np.all(start[16:]<=t[16:])


def test_step_and_plateau_are_preserved_while_isolated_spike_is_removed():
    t=np.arange(0,100,0.5);x=np.where(t<50,10.,14.)
    _,bad=detect(t,x,config()['cleaning'])
    assert not bad.any()
    x[30]=40
    _,bad=detect(t,x,config()['cleaning'])
    assert bad[30]
    assert bad.sum()==1


def test_delay_sign_and_constant_rejection_on_common_anchors():
    rng=np.random.default_rng(83);q=rng.normal(size=800)
    response=np.r_[np.zeros(24),q[:-24]]
    indices=np.arange(80,600)
    curve,n,reason=score_curve(q,response,indices,120)
    assert reason is None and n==len(indices)
    assert np.nanargmax(curve)*0.5==12
    assert curve[24]>0.9999
    constant,_,_=score_curve(q,np.zeros(800),indices,120)
    assert np.isnan(constant).all()


def test_missing_response_removes_same_anchor_for_every_candidate_lag():
    rng=np.random.default_rng(3);q=rng.normal(size=400);g=q.copy();g[180]=np.nan
    _,n,_=score_curve(q,g,np.arange(100,250),20,min_support=0.5)
    assert n==150-21
